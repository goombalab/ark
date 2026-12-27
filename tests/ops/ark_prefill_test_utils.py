"""Deterministic inputs and strict cross-implementation agreement checks.

These tolerances check implementation parity, not the selected oracle accuracy
contract. Independent accuracy tests use precision_policy separately.
"""

import gc
import torch
import triton
import triton.language as tl
import torch.nn.functional as F
from contextlib import nullcontext

RUNTIME_GEOMETRIES = (
    (1, 64, 4, 2, 16, 16, 64),
    (1, 64, 8, 4, 64, 64, 64),
    (2, 128, 8, 4, 32, 32, 64),
    (4, 64, 4, 2, 16, 16, 64),
    (8, 64, 4, 2, 16, 16, 64),
    (3, 70, 6, 2, 31, 96, 64),
    (1, 4160, 2, 1, 8, 8, 64),
)


def _leaf(value: torch.Tensor) -> torch.Tensor:
    return value.detach().requires_grad_(True)


def _boundary_tokens(sequence_length: int) -> tuple[int, ...]:
    return tuple(
        sorted(
            {
                0,
                min(63, sequence_length - 1),
                min(64, sequence_length - 1),
                sequence_length - 1,
            }
        )
    )


def _inputs(
    device: torch.device,
    geometry: tuple[int, int, int, int, int, int, int],
    *,
    structural_case: str | None = None,
    log_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    batch, sequence, query_heads, state_heads, dimension, value_dimension, _ = geometry
    generator = torch.Generator(device=device).manual_seed(20260810)

    def normal(shape, dtype, scale):
        return (
            torch.randn(
                shape,
                device=device,
                dtype=dtype,
                generator=generator,
            )
            * scale
        )

    q_log = _leaf(normal((batch, sequence, query_heads, dimension), log_dtype, 0.1))
    k_log = _leaf(normal((batch, sequence, state_heads, dimension), log_dtype, 0.1))
    value = _leaf(
        normal(
            (batch, sequence, state_heads, value_dimension),
            torch.bfloat16,
            0.1,
        )
    )
    gate_value = (
        F.logsigmoid(normal((batch, sequence, state_heads), torch.float32, 1.0)) / 4.0
    )
    token = torch.arange(sequence, device=device).reshape(1, sequence, 1)
    head = torch.arange(state_heads, device=device).reshape(1, 1, state_heads)
    route = ((token + head) % 5 != 0).expand(batch, -1, -1).clone()
    for index, token_index in enumerate(_boundary_tokens(sequence)):
        state_head = index % state_heads
        route[:, token_index, state_head] = index % 2 == 0
        gate_value[:, token_index, state_head] = -torch.inf
    if structural_case == "alpha-zero-beta-one":
        gate_value[:, 9, :] = -torch.inf
        route[:, 9, :] = True
    elif structural_case == "alpha-zero-beta-zero":
        gate_value[:, 17, :] = -torch.inf
        route[:, 17, :] = False
    elif structural_case == "mid-chunk-resets":
        gate_value[:, 7, :] = -torch.inf
        gate_value[:, 37, :] = -torch.inf
        route[:, 7, :] = True
        route[:, 37, :] = False
    elif structural_case == "tiny-old-mass":
        gate_value[:, 31, :] = -1000.0
        route[:, 31, :] = True
    elif structural_case is not None:
        raise ValueError(f"unknown structural case: {structural_case}")
    raw_gate = _leaf(gate_value)
    attention_mean = _leaf(
        normal(
            (batch, sequence, query_heads, value_dimension),
            torch.float32,
            0.01,
        )
    )
    attention_log_mass = _leaf(normal((batch, sequence, query_heads), torch.float32, 0.1))
    upstream = normal(
        (batch, sequence, query_heads, value_dimension),
        torch.bfloat16,
        0.25,
    )
    return {
        "q_log": q_log,
        "k_log": k_log,
        "value": value,
        "raw_gate": raw_gate,
        "route": route,
        "attention_mean": attention_mean,
        "attention_log_mass": attention_log_mass,
        "upstream": upstream,
    }


def _run(
    prefill,
    geometry: tuple[int, int, int, int, int, int, int],
    *,
    stream: torch.cuda.Stream | None = None,
    structural_case: str | None = None,
    log_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    device = torch.device("cuda", torch.cuda.current_device())
    context = torch.cuda.stream(stream) if stream is not None else nullcontext()
    with context:
        inputs = _inputs(
            device, geometry, structural_case=structural_case, log_dtype=log_dtype
        )
        output, final_state = prefill(
            q_log=inputs["q_log"],
            k_log=inputs["k_log"],
            v=inputs["value"],
            raw_gate=inputs["raw_gate"],
            route=inputs["route"],
            attention_mean=inputs["attention_mean"],
            attention_log_mass=inputs["attention_log_mass"],
            scale=geometry[4] ** -0.5,
            layer_idx=0,
            output_final_state=True,
        )
        torch.autograd.backward(output, inputs["upstream"])
    torch.cuda.synchronize(device)

    for token_index in _boundary_tokens(geometry[1]):
        reset_heads = torch.isneginf(inputs["raw_gate"][:, token_index])
        reset_grad = inputs["raw_gate"].grad[:, token_index][reset_heads]
        assert bool((reset_grad == 0.0).all())
    assert bool((inputs["k_log"].grad[~inputs["route"]] == 0.0).all())
    assert bool((inputs["value"].grad[~inputs["route"]] == 0.0).all())

    observed = {
        "output": output,
        "final_mean": final_state.mean,
        "final_log_mass": final_state.log_mass,
        "grad_q": inputs["q_log"].grad,
        "grad_k": inputs["k_log"].grad,
        "grad_v": inputs["value"].grad,
        "grad_gate": inputs["raw_gate"].grad,
        "grad_attention_mean": inputs["attention_mean"].grad,
        "grad_attention_log_mass": inputs["attention_log_mass"].grad,
    }
    for name, tensor in observed.items():
        assert tensor is not None
        if name != "final_log_mass":
            assert bool(torch.isfinite(tensor).all()), name
    result = {name: tensor.detach().cpu() for name, tensor in observed.items()}
    del inputs, output, final_state, observed
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _assert_close(
    actual: dict[str, torch.Tensor],
    expected: dict[str, torch.Tensor],
) -> None:
    assert actual.keys() == expected.keys()
    bf16_results = {"output", "grad_q", "grad_k", "grad_v"}
    for name in actual:
        actual_value = actual[name].float()
        expected_value = expected[name].float()
        assert torch.equal(torch.isneginf(actual_value), torch.isneginf(expected_value))
        assert torch.equal(torch.isposinf(actual_value), torch.isposinf(expected_value))
        finite = torch.isfinite(expected_value)
        assert bool(torch.isfinite(actual_value[finite]).all()), name
        actual_finite = actual_value[finite]
        expected_finite = expected_value[finite]
        if not bool(torch.count_nonzero(expected_finite)):
            torch.testing.assert_close(
                actual_finite,
                expected_finite,
                rtol=0.0,
                atol=0.0,
                msg=lambda message, name=name: f"{name}: {message}",
            )
            continue
        rtol = 1e-2 if name in bf16_results else 5e-4
        atol = 1e-5 if name in bf16_results else 1e-6
        torch.testing.assert_close(
            actual_finite,
            expected_finite,
            rtol=rtol,
            atol=atol,
            msg=lambda message, name=name: f"{name}: {message}",
        )
        error_norm = torch.linalg.vector_norm(actual_finite - expected_finite)
        reference_norm = torch.linalg.vector_norm(expected_finite).clamp_min(1e-12)
        relative_l2 = float(error_norm / reference_norm)
        l2_limit = 1e-2 if name in bf16_results else 5e-4
        assert relative_l2 <= l2_limit, (name, relative_l2, l2_limit)


def matrix_prefill_with_recomputed_state(q, k, v, g, r, tm, tl, *, scale,
                                        output_final_state=False, **kwargs):
    """Check the public non-strict output and the separate low-level final state."""
    from fla.ops.ark.log_state_recurrence.chunk import _pad_final_chunk, normalized_ark_log_feature_prefill
    from fla.ops.ark.log_state_recurrence.chunk_fwd import chunk_log_state_gla_fwd

    out = normalized_ark_log_feature_prefill(
        q, k, v, g, r, tm, tl, scale=scale, strict_positive=False,
    )
    if not output_final_state:
        return out
    with torch.no_grad():
        args, _ = _pad_final_chunk(q, k, v, g, r, tm, tl)
        state = chunk_log_state_gla_fwd(*args[:5], scale=scale).final_state
    return out, state


def _check_prefill_against_independent_oracle(
    prefill,
    precision_policy,
    sequence,
    coordinates,
    geometry=(1, 4, 2, 16, 16),
    execution=None,
    value_dtype=torch.bfloat16,
    *,
    check_backward=True,
    mode="ordinary",
    additional_prefills=(),
):
    """Share inputs and references across implementations of the same backend.

    Each implementation retains its own output, state and backward checks.
    """
    generator = torch.Generator(device="cuda").manual_seed(73421)

    def normal(shape, dtype):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)

    B, HQ, HS, D, V = geometry
    if coordinates == "ordinary":
        q = 1 + 0.1 * normal((B, sequence, HQ, D), torch.bfloat16)
        k = 1 + 0.1 * normal((B, sequence, HS, D), torch.bfloat16)
        attention_log = normal((B, sequence, HQ), torch.float32)
    else:
        q = torch.full((B, sequence, HQ, D), -1000.0, device="cuda")
        k = torch.full((B, sequence, HS, D), -1000.0, device="cuda")
        q[..., 0] = 0
        k[..., 1] = 0
        attention_log = torch.full((B, sequence, HQ), -1001.0, device="cuda")
    value = normal((B, sequence, HS, V), value_dtype)
    gate = -torch.rand((B, sequence, HS), device="cuda", generator=generator) / 4
    attention_mean = normal((B, sequence, HQ, V), torch.float32)
    route = torch.rand((B, sequence, HS), device="cuda", generator=generator) > 0.3
    route[:, 0] = True
    if mode == "resets":
        for pos in (0, 15, 16, 63, 64, 127):
            if pos < sequence:
                gate[:, pos] = -float("inf")
    elif mode == "empty":
        route.zero_()
    elif mode == "strong-decay":
        gate.mul_(1000)
    upstream = normal((B, sequence, HQ, V), value_dtype)
    scale = D**-0.5
    # Exercise both the original feature transformation and the public
    # BF16 log-coordinate boundary, including extreme-log cases.
    q_log, k_log = (q.float().log(), k.float().log()) if coordinates == "ordinary" else (q, k)
    for query, key, transform in ((q, k, coordinates == "ordinary"),
                                  (q_log.bfloat16(), k_log.bfloat16(), False)):
        source = (query, key, value, gate, attention_mean, attention_log)
        _check_prefill_values((prefill, *additional_prefills), precision_policy, source, route,
                              upstream, scale, transform, execution, check_backward)


def _check_prefill_values(implementations, precision_policy, source, route, upstream,
                          scale, transform, execution, check_backward):
    from tests.ops.ark_log_feature_reference import normalized_log_feature_gla_reference
    from tests.ark_low_precision_baseline import eager_log_feature_prefill

    value = source[2]

    def leaves(dtype=None):
        return tuple(
            x.detach().to(dtype or x.dtype).clone().requires_grad_(check_backward) for x in source
        )

    def logs(items):
        q, k = items[:2]
        if transform:
            # Preserve BF16 feature storage, compute the feature transform in FP32.
            work = torch.float64 if q.dtype == torch.float64 else torch.float32
            return q.to(work).log(), k.to(work).log()
        return q, k

    results = []
    for implementation in implementations:
        actual_leaves = leaves()

        def operation(*values):
            q_arg, k_arg = logs(values)
            return implementation(
                q_arg, k_arg, values[2], values[3], route, values[4], values[5],
                scale=scale, output_final_state=True,
            )

        run = execution.operator(operation, actual_leaves) if execution is not None else operation
        output, state = run(*actual_leaves)
        actual_grads = (torch.autograd.grad(output, actual_leaves, upstream)
                        if check_backward else None)
        results.append((output, state, actual_grads))

    oracle_leaves = leaves(torch.float64)
    q_log, k_log = logs(oracle_leaves)
    oracle = normalized_log_feature_gla_reference(
        q_log,
        k_log,
        oracle_leaves[2],
        oracle_leaves[3],
        route,
        scale=scale,
    )
    linear_weight = torch.sigmoid(oracle.log_mass - oracle_leaves[5])
    expected = (
        linear_weight[..., None] * oracle.mean
        + (1 - linear_weight[..., None]) * oracle_leaves[4]
    )
    if check_backward:
        expected_grads = torch.autograd.grad(expected, oracle_leaves, upstream.double())

    baseline = baseline_grads = None
    if precision_policy.requires_baseline(
        "forward"
    ) or precision_policy.requires_baseline("backward"):
        baseline_leaves = leaves()
        q_log, k_log = logs(baseline_leaves)
        baseline = eager_log_feature_prefill(
            q_log,
            k_log,
            baseline_leaves[2],
            baseline_leaves[3],
            route,
            baseline_leaves[4],
            baseline_leaves[5],
            scale=scale,
        )
        if check_backward:
            baseline_grads = torch.autograd.grad(
                baseline, baseline_leaves, upstream.to(baseline.dtype)
            )
    for output, state, actual_grads in results:
        precision_policy.assert_close(
            output.double(), expected, kind="forward", baseline=baseline
        )
        if check_backward:
            for index, (actual, reference) in enumerate(zip(actual_grads, expected_grads)):
                precision_policy.assert_close(
                    actual.double(),
                    reference,
                    kind="backward",
                    baseline=None if baseline_grads is None else baseline_grads[index],
                    msg=lambda message, index=index: f"gradient {index}: {message}",
                )
            assert output.dtype == upstream.dtype == value.dtype
            assert all(g.dtype == x.dtype for g, x in zip(actual_grads, source))
            assert torch.count_nonzero(actual_grads[1][~route]) == 0
            assert torch.count_nonzero(actual_grads[2][~route]) == 0
        precision_policy.assert_close(
            state.mean.double(), oracle.final_state.mean, kind="state"
        )
        precision_policy.assert_close(
            state.log_mass.double(), oracle.final_state.log_mass, kind="log"
        )


@triton.jit
def _canonical_log_five_kernel(
    log0,
    log1,
    log2,
    log3,
    log4,
    flag,
    n0,
    n1,
    n2,
    n3,
    n4,
    BLOCK: tl.constexpr,
):
    """Validate five canonical log-coordinate tensors in one device pass."""

    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    item0 = tl.load(log0 + offsets, mask=offsets < n0, other=0.0)
    item1 = tl.load(log1 + offsets, mask=offsets < n1, other=0.0)
    item2 = tl.load(log2 + offsets, mask=offsets < n2, other=0.0)
    item3 = tl.load(log3 + offsets, mask=offsets < n3, other=0.0)
    item4 = tl.load(log4 + offsets, mask=offsets < n4, other=0.0)
    valid = (
        tl.where(
            offsets < n0,
            (item0 == item0) & (item0 != float("inf")),
            True,
        )
        & tl.where(
            offsets < n1,
            (item1 == item1) & (item1 != float("inf")),
            True,
        )
        & tl.where(
            offsets < n2,
            (item2 == item2) & (item2 != float("inf")),
            True,
        )
        & tl.where(
            offsets < n3,
            (item3 == item3) & (item3 != float("inf")),
            True,
        )
        & tl.where(
            offsets < n4,
            (item4 == item4) & (item4 != float("inf")),
            True,
        )
    )
    tl.atomic_min(flag, 0, mask=(tl.min(valid, axis=0) == 0))


@triton.jit
def _absent_mean_zero_four_kernel(
    mean0,
    mean1,
    mean2,
    mean3,
    log0,
    log1,
    log2,
    log3,
    flag,
    n0,
    n1,
    n2,
    n3,
    V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Check four ``mu == 0 wherever ell == -inf`` invariants."""

    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    present0 = offsets < n0
    present1 = offsets < n1
    present2 = offsets < n2
    present3 = offsets < n3
    item0 = tl.load(mean0 + offsets, mask=present0, other=0.0)
    item1 = tl.load(mean1 + offsets, mask=present1, other=0.0)
    item2 = tl.load(mean2 + offsets, mask=present2, other=0.0)
    item3 = tl.load(mean3 + offsets, mask=present3, other=0.0)
    log_item0 = tl.load(log0 + offsets // V, mask=present0, other=0.0)
    log_item1 = tl.load(log1 + offsets // V, mask=present1, other=0.0)
    log_item2 = tl.load(log2 + offsets // V, mask=present2, other=0.0)
    log_item3 = tl.load(log3 + offsets // V, mask=present3, other=0.0)
    valid = (
        tl.where(present0, (log_item0 != -float("inf")) | (item0 == 0.0), True)
        & tl.where(
            present1,
            (log_item1 != -float("inf")) | (item1 == 0.0),
            True,
        )
        & tl.where(
            present2,
            (log_item2 != -float("inf")) | (item2 == 0.0),
            True,
        )
        & tl.where(
            present3,
            (log_item3 != -float("inf")) | (item3 == 0.0),
            True,
        )
    )
    tl.atomic_min(flag, 0, mask=(tl.min(valid, axis=0) == 0))
