"""End-to-end auxiliary-loss coverage for ReLU, EXP, and 1+ELU.

These tests deliberately enter through :class:`AuxLoss.forward`, keep the
feature-map preactivations as autograd leaves, and compare the alignment value
and every input gradient with an independently assembled FP64 reference.

The matrix covers:

* ReLU, EXP, and 1+ELU, including ReLU's exact-zero derivative contract;
* Hkv-headed and Hq-headed key feature layouts;
* first, middle, last, and duplicate causal query indices;
* exact router endpoints and mixed interior scores;
* ordinary and steep cumulative decay;
* aligned-high, disjoint-maximum, and all-negative feature-map tails;
* the production mix-vs-quadratic KL alignment objective; and
* small CUDA forward/backward cases that dispatch the appropriate ReLU fused
  or strict-positive log-feature Triton operation.

The CPU reference intentionally performs the feature-map log kernel in FP64.
The production kernel uses FP32 element math, so comparisons use a tight FP32
rounding envelope rather than expecting bitwise equality.
"""

from __future__ import annotations
from tests.ops.auxiliary_reference import compute_alignment_eager

from tests.ops.auxiliary_test_utils import auxiliary_dispatch_spy, auxiliary_dispatch_count
import math
import os
from typing import Mapping

import pytest
import torch
import torch.nn.functional as F

import tests.ops.auxiliary_reference as aux_module
from fla.models.ark.ark_aux_loss import AuxLoss
from fla.ops.ark.auxiliary.positive_feature_log_dot import (
    log_positive_feature_dot_from_preactivations,
)


FEATURE_MAPS = ("exp", "1+elu")
ALL_FEATURE_MAPS = ("relu",) + FEATURE_MAPS
KEY_LAYOUTS = ("hkv", "hq")
DECAY_CASES = ("ordinary", "steep")
ROUTER_CASES = ("endpoints", "mixed")
INDEX_CASES = ("first", "middle", "last", "mixed_duplicate")
FEATURE_CASES = (
    "ordinary",
    "aligned_high",
    "disjoint_maxima",
    "all_negative_tail",
)
ALIGNMENT_LOSS_TYPES = (
    "mix_vs_quadratic_KL",
)

GRADIENT_INPUTS = (
    "q",
    "k",
    "q_preactivation",
    "k_preactivation",
    "logf_cumsum",
    "router_scores",
)

BATCH = 2
TOKENS = 6
QUERY_HEADS = 4
KV_HEADS = 2
GROUPS = QUERY_HEADS // KV_HEADS
ATTENTION_DIM = 3
FEATURE_DIM = 4
NUM_AUX_QUERIES = 4
LINEAR_SCALE = FEATURE_DIM**-0.5
ROUTER_THRESHOLD = 0.5
PRODUCTION_STABLE_FUSED_MAX_MS = 60_000.0
PRODUCTION_STABLE_FUSED_MAX_PEAK_GIB = 1.5
PRODUCTION_RELU_COLD_MAX_MS = 60_000.0
PRODUCTION_RELU_WARM_MAX_MS = 100.0
PRODUCTION_RELU_MAX_PEAK_GIB = 8.0


def _log_feature_linear_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    linear_scale: float,
    feature_map: str,
) -> torch.Tensor:
    return aux_module._LogFeatureLinearEager.apply(
        q,
        k,
        float(linear_scale),
        aux_module._LOG_FEATURE_CODES[feature_map],
    )

def _production_perf_enforced() -> bool:
    enforce = (
        os.environ.get("ARK_ENFORCE_PRODUCTION_AUX_PERF", "0") == "1"
    )
    if enforce:
        device_name = torch.cuda.get_device_name().upper()
        assert "B300" in device_name, (
            "production auxiliary performance limits are calibrated only for "
            f"GB300/B300, got {torch.cuda.get_device_name()!r}"
        )
    return enforce


def _query_indices(case: str) -> torch.Tensor:
    middle = TOKENS // 2
    if case == "first":
        return torch.zeros((BATCH, NUM_AUX_QUERIES), dtype=torch.int64)
    if case == "middle":
        return torch.full(
            (BATCH, NUM_AUX_QUERIES),
            middle,
            dtype=torch.int64,
        )
    if case == "last":
        return torch.full(
            (BATCH, NUM_AUX_QUERIES),
            TOKENS - 1,
            dtype=torch.int64,
        )
    if case == "mixed_duplicate":
        return torch.tensor(
            [
                [0, middle, TOKENS - 1, middle],
                [TOKENS - 1, 0, TOKENS - 1, middle],
            ],
            dtype=torch.int64,
        )
    raise AssertionError(f"unknown index case {case!r}")


def _router_scores(case: str) -> torch.Tensor:
    if case == "endpoints":
        positions = torch.arange(
            BATCH * TOKENS * KV_HEADS,
            dtype=torch.int64,
        ).reshape(BATCH, TOKENS, KV_HEADS)
        return (positions.remainder(2) == 0).to(torch.float64)
    if case == "mixed":
        first = torch.tensor(
            [
                [0.0, 1.0],
                [0.25, 0.75],
                [0.5, 0.5001],
                [1.0, 0.0],
                [0.90, 0.10],
                [0.49, 0.51],
            ],
            dtype=torch.float64,
        )
        return torch.stack((first, first.flip((0, 1))), dim=0)
    raise AssertionError(f"unknown router case {case!r}")


def _tail_patterns(
    feature_map: str,
    feature_case: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if feature_map == "relu":
        high = 1000.0
    elif feature_map == "exp":
        high = 83.0
    elif feature_map == "1+elu":
        # log(1 + high) is large while the preactivation remains finite in
        # BF16.  Squaring the materialized feature overflows FP32.
        high = 1.0e20
    else:
        raise AssertionError(feature_map)

    if feature_case == "aligned_high":
        if feature_map == "relu":
            q_pattern = [high, -1.0, 0.0, 2.0]
            k_pattern = [high, -2.0, 0.0, 3.0]
        else:
            q_pattern = [high, -120.0, -200.0, -240.0]
            k_pattern = [high, -120.0, -200.0, -240.0]
    elif feature_case == "disjoint_maxima":
        if feature_map == "relu":
            q_pattern = [high, -1.0, 0.0, 2.0]
            k_pattern = [-2.0, high, 0.0, 3.0]
        else:
            q_pattern = [high, -120.0, -200.0, -240.0]
            k_pattern = [-120.0, high, -200.0, -240.0]
    elif feature_case == "all_negative_tail":
        if feature_map == "relu":
            q_pattern = [-1000.0, -1.0, 0.0, -0.125]
            k_pattern = [-500.0, 0.0, -2.0, -0.25]
        else:
            q_pattern = [-120.0, -140.0, -160.0, -180.0]
            k_pattern = [-130.0, -150.0, -170.0, -190.0]
    else:
        raise AssertionError(feature_case)
    return (
        torch.tensor(q_pattern, dtype=torch.float64),
        torch.tensor(k_pattern, dtype=torch.float64),
    )


def _make_base_case(
    *,
    feature_map: str,
    key_layout: str,
    feature_case: str,
    decay_case: str,
    router_case: str,
    index_case: str,
) -> dict[str, torch.Tensor]:
    seed = (
        91001
        + 1000 * ALL_FEATURE_MAPS.index(feature_map)
        + 100 * KEY_LAYOUTS.index(key_layout)
        + 10 * FEATURE_CASES.index(feature_case)
        + DECAY_CASES.index(decay_case)
    )
    generator = torch.Generator().manual_seed(seed)

    q = 0.35 * torch.randn(
        BATCH,
        TOKENS,
        QUERY_HEADS,
        ATTENTION_DIM,
        generator=generator,
        dtype=torch.float64,
    )
    k = 0.35 * torch.randn(
        BATCH,
        TOKENS,
        KV_HEADS,
        ATTENTION_DIM,
        generator=generator,
        dtype=torch.float64,
    )

    key_heads = QUERY_HEADS if key_layout == "hq" else KV_HEADS
    if feature_case == "ordinary":
        q_preactivation = 1.4 * torch.randn(
            BATCH,
            TOKENS,
            QUERY_HEADS,
            FEATURE_DIM,
            generator=generator,
            dtype=torch.float64,
        )
        k_preactivation = 1.4 * torch.randn(
            BATCH,
            TOKENS,
            key_heads,
            FEATURE_DIM,
            generator=generator,
            dtype=torch.float64,
        )
        # Exercise the 1+ELU branch point and ordinary positive/negative values.
        q_preactivation[0, 0, 0] = torch.tensor(
            [0.0, -0.5, 0.75, -2.0],
            dtype=torch.float64,
        )
        k_preactivation[1, -1, -1] = torch.tensor(
            [-1.25, 0.0, 1.5, -0.25],
            dtype=torch.float64,
        )
    else:
        q_pattern, k_pattern = _tail_patterns(feature_map, feature_case)
        q_preactivation = q_pattern.reshape(1, 1, 1, FEATURE_DIM).expand(
            BATCH,
            TOKENS,
            QUERY_HEADS,
            FEATURE_DIM,
        ).clone()
        k_preactivation = k_pattern.reshape(1, 1, 1, FEATURE_DIM).expand(
            BATCH,
            TOKENS,
            key_heads,
            FEATURE_DIM,
        ).clone()

        # Keep token/head rows distinct so the causal distribution and every
        # key-gradient reduction are observable.
        token_shift = torch.arange(
            TOKENS,
            dtype=torch.float64,
        ).reshape(1, TOKENS, 1, 1)
        query_head_shift = torch.arange(
            QUERY_HEADS,
            dtype=torch.float64,
        ).reshape(1, 1, QUERY_HEADS, 1)
        key_head_shift = torch.arange(
            key_heads,
            dtype=torch.float64,
        ).reshape(1, 1, key_heads, 1)
        batch_shift = torch.arange(
            BATCH,
            dtype=torch.float64,
        ).reshape(BATCH, 1, 1, 1)
        q_preactivation = (
            q_preactivation
            + 0.125 * token_shift
            + 0.0625 * query_head_shift
            + 0.03125 * batch_shift
        )
        k_preactivation = (
            k_preactivation
            - 0.09375 * token_shift
            - 0.046875 * key_head_shift
            - 0.015625 * batch_shift
        )

    token = torch.arange(TOKENS, dtype=torch.float64).reshape(1, TOKENS, 1)
    head = torch.arange(QUERY_HEADS, dtype=torch.float64).reshape(
        1,
        1,
        QUERY_HEADS,
    )
    batch = torch.arange(BATCH, dtype=torch.float64).reshape(BATCH, 1, 1)
    if decay_case == "ordinary":
        steps = -0.03 - 0.007 * token - 0.004 * head - 0.003 * batch
    elif decay_case == "steep":
        steps = -45.0 - 3.0 * token - 2.0 * head - batch
    else:
        raise AssertionError(decay_case)
    logf_cumsum = steps.cumsum(dim=1)

    router_scores = _router_scores(router_case)
    router_logits = torch.logit(router_scores.clamp(1.0e-6, 1.0 - 1.0e-6))
    return {
        "q": q,
        "k": k,
        "q_preactivation": q_preactivation,
        "k_preactivation": k_preactivation,
        "logf_cumsum": logf_cumsum,
        "router_scores": router_scores,
        "router_logits": router_logits,
        "idx": _query_indices(index_case),
    }


def _log_feature(preactivation: torch.Tensor, feature_map: str) -> torch.Tensor:
    if feature_map == "exp":
        return preactivation
    if feature_map == "1+elu":
        return torch.where(
            preactivation >= 0.0,
            torch.log1p(preactivation.clamp_min(0.0)),
            preactivation,
        )
    raise AssertionError(feature_map)


def _materialized_feature(
    preactivation: torch.Tensor,
    feature_map: str,
) -> torch.Tensor:
    if feature_map == "relu":
        return torch.relu(preactivation)
    if feature_map == "exp":
        # The stable model path intentionally aliases the EXP preactivation:
        # AuxLoss consumes q/k_preactivation and never forms raw exp(q)*exp(k).
        return preactivation
    if feature_map == "1+elu":
        return torch.where(
            preactivation >= 0.0,
            1.0 + preactivation,
            torch.exp(preactivation),
        )
    raise AssertionError(feature_map)


def _safe_log(value: torch.Tensor) -> torch.Tensor:
    return torch.log(value.clamp_min(torch.finfo(value.dtype).tiny))


def _reference_loss(
    loss_type: str,
    p_softmax: torch.Tensor,
    p_linear: torch.Tensor,
    logits_att: torch.Tensor,
    logits_lin: torch.Tensor,
) -> torch.Tensor:
    if loss_type == "mix_vs_quadratic_KL":
        neg_inf = float("-inf")
        log_quad = F.log_softmax(logits_att.detach(), dim=2)
        log_att = F.log_softmax(logits_att, dim=2)

        has_lin = logits_lin.detach().amax(dim=2, keepdim=True) > neg_inf
        lse_lin = torch.logsumexp(
            torch.where(has_lin, logits_lin, 0.0),
            dim=2,
            keepdim=True,
        )
        log_lin = torch.where(has_lin, logits_lin - lse_lin, neg_inf)

        shift = torch.maximum(log_att, log_lin).detach()
        shift = torch.where(shift == neg_inf, 0.0, shift)
        att_weight = torch.exp(log_att - shift)
        lin_weight = torch.exp(log_lin - shift)
        mix_mass = p_softmax * att_weight + p_linear * lin_weight
        has_mass = mix_mass.detach() > 0.0
        mix_log = torch.where(
            has_mass,
            shift
            + torch.log(torch.where(has_mass, mix_mass, 1.0)),
            neg_inf,
        )
        row_has_mass = has_mass.any(dim=2, keepdim=True)
        mix_lse = torch.logsumexp(
            torch.where(row_has_mass, mix_log, 0.0),
            dim=2,
            keepdim=True,
        )
        mix_log = mix_log - mix_lse
        pointwise = torch.where(
            has_mass,
            log_quad.exp() * (log_quad - mix_log),
            0.0,
        )
        return pointwise.sum(dim=2).mean()

    raise AssertionError(loss_type)


def _reference_alignment(
    tensors: Mapping[str, torch.Tensor],
    *,
    feature_map: str,
    loss_type: str,
    idx: torch.Tensor,
    operand_dtype=None,
) -> torch.Tensor:
    q = tensors["q"]
    k = tensors["k"]
    q_preactivation = tensors["q_preactivation"]
    k_preactivation = tensors["k_preactivation"]
    logf_cumsum = tensors["logf_cumsum"]
    router_logits = tensors.get("router_logits")
    router_scores = tensors.get("router_scores")

    bidx = torch.arange(BATCH, device=q.device)[:, None]
    q_selected = q[bidx, idx].reshape(
        BATCH,
        idx.shape[1],
        KV_HEADS,
        GROUPS,
        ATTENTION_DIM,
    )
    decay = (
        logf_cumsum[bidx, idx]
        .reshape(BATCH, idx.shape[1], KV_HEADS, GROUPS)
        .unsqueeze(2)
        - logf_cumsum.reshape(
            BATCH,
            TOKENS,
            KV_HEADS,
            GROUPS,
        ).unsqueeze(1)
    )
    causal = (
        torch.arange(TOKENS, device=q.device)[None, None, :, None, None]
        <= idx[:, :, None, None, None]
    )
    neg_inf = torch.finfo(q.dtype).min
    logits_att = torch.einsum(
        "bqhgd,bthd->bqthg",
        q_selected.to(operand_dtype or q.dtype),
        k.to(operand_dtype or k.dtype),
    ).to(q.dtype) / math.sqrt(ATTENTION_DIM)
    logits_att = torch.where(causal, logits_att + decay, neg_inf)

    if feature_map == "relu":
        q_feature = torch.relu(q_preactivation)
        k_feature = torch.relu(k_preactivation)
        q_feature_selected = q_feature[bidx, idx].reshape(
            BATCH,
            idx.shape[1],
            KV_HEADS,
            GROUPS,
            FEATURE_DIM,
        )
        if k_feature.shape[2] == QUERY_HEADS:
            k_feature_grouped = k_feature.reshape(
                BATCH,
                TOKENS,
                KV_HEADS,
                GROUPS,
                FEATURE_DIM,
            )
        else:
            k_feature_grouped = k_feature.unsqueeze(3).expand(
                BATCH,
                TOKENS,
                KV_HEADS,
                GROUPS,
                FEATURE_DIM,
            )
        linear_dot = torch.einsum(
            "bqhgd,bthgd->bqthg",
            q_feature_selected.to(operand_dtype or q.dtype),
            k_feature_grouped.to(operand_dtype or k.dtype),
        ).to(q.dtype) * LINEAR_SCALE
        if loss_type == "mix_vs_quadratic_KL":
            positive_mass = linear_dot > 0.0
            logits_lin = torch.where(
                positive_mass,
                torch.log(
                    torch.where(
                        positive_mass,
                        linear_dot,
                        torch.ones_like(linear_dot),
                    )
                ),
                float("-inf"),
            )
        else:
            logits_lin = _safe_log(linear_dot)
    else:
        q_log_feature = _log_feature(q_preactivation, feature_map)
        k_log_feature = _log_feature(k_preactivation, feature_map)
        q_log_selected = q_log_feature[bidx, idx].reshape(
            BATCH,
            idx.shape[1],
            KV_HEADS,
            GROUPS,
            FEATURE_DIM,
        )
        if k_log_feature.shape[2] == QUERY_HEADS:
            k_log_grouped = k_log_feature.reshape(
                BATCH,
                TOKENS,
                KV_HEADS,
                GROUPS,
                FEATURE_DIM,
            )
        else:
            k_log_grouped = k_log_feature.unsqueeze(3).expand(
                BATCH,
                TOKENS,
                KV_HEADS,
                GROUPS,
                FEATURE_DIM,
            )
        logits_lin = (
            torch.logsumexp(
                q_log_selected[:, :, None] + k_log_grouped[:, None],
                dim=-1,
            )
            + math.log(LINEAR_SCALE)
        )
    lin_fill = (
        float("-inf")
        if loss_type == "mix_vs_quadratic_KL"
        else torch.finfo(logits_lin.dtype).min
    )
    logits_lin = torch.where(causal, logits_lin + decay, lin_fill)

    if router_logits is None:
        p_softmax, p_linear = router_scores, 1.0 - router_scores
    else:
        p_softmax, p_linear = router_logits.sigmoid(), (-router_logits).sigmoid()
    p_softmax = p_softmax.unsqueeze(1).unsqueeze(-1)
    p_linear = p_linear.unsqueeze(1).unsqueeze(-1)
    return _reference_loss(
        loss_type,
        p_softmax,
        p_linear,
        logits_att,
        logits_lin,
    )


def _make_leaves(
    base: Mapping[str, torch.Tensor],
    *,
    dtype: torch.dtype,
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    inputs = GRADIENT_INPUTS if "router_scores" in base else (*GRADIENT_INPUTS[:-1], "router_logits")
    return {
        name: base[name]
        .to(device=device, dtype=dtype)
        .detach()
        .clone()
        .requires_grad_(True)
        for name in inputs
    }


def _run_forward(
    base: Mapping[str, torch.Tensor],
    *,
    feature_map: str,
    loss_type: str,
    dtype: torch.dtype,
    device: torch.device | str,
    fused: bool = False,
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, torch.Tensor | None],
    tuple[torch.Tensor | None, torch.Tensor | None],
    dict[str, torch.Tensor],
]:
    leaves = _make_leaves(base, dtype=dtype, device=device)
    if fused:
        leaves["router_logits"] = leaves.pop("router_scores").detach().float().logit().to(dtype).requires_grad_()
        leaves["logf_cumsum"] = (
            base["logf_cumsum"]
            .to(device=device, dtype=torch.float32)
            .detach()
            .clone()
            .requires_grad_(True)
        )
    idx = base["idx"].to(device=device)
    q_feature = _materialized_feature(
        leaves["q_preactivation"],
        feature_map,
    )
    k_feature = _materialized_feature(
        leaves["k_preactivation"],
        feature_map,
    )
    aux = AuxLoss(
        detach_inputs_for_aux_loss=False,
        num_aux_queries=idx.shape[1],
        router_threshold=ROUTER_THRESHOLD,
        feature_map=feature_map,
    ).to(device)
    stable_preactivations = (
        {}
        if feature_map == "relu"
        else {
            "q_feature_preactivation": leaves["q_preactivation"],
            "k_feature_preactivation": leaves["k_preactivation"],
        }
    )
    common = {
        "q": leaves["q"],
        "k": leaves["k"],
        "q_feature": q_feature if feature_map == "relu" else None,
        "k_feature": k_feature if feature_map == "relu" else None,
        "logf_cumsum": leaves["logf_cumsum"],
        "linear_scale": LINEAR_SCALE,
        **stable_preactivations,
    }
    router_name = "router_logits" if fused else "router_scores"
    common[router_name] = leaves[router_name]
    if not fused:
        alignment = compute_alignment_eager(aux,idx=idx, **common)
        hard_linear = (
            leaves["router_scores"] <= ROUTER_THRESHOLD
        ).to(leaves["router_scores"].dtype)
        soft_linear = 1.0 - leaves["router_scores"]
        linear_per_token = soft_linear + (hard_linear - soft_linear).detach()
        batch_size = leaves["router_scores"].shape[0]
        output = {
            "alignment": alignment,
            "linear_sum": linear_per_token.reshape(batch_size, -1).sum(
                dim=1, dtype=torch.float32
            ),
            "token_count": torch.full(
                (batch_size,),
                leaves["router_scores"].numel() // batch_size,
                device=device,
                dtype=torch.float32,
            ),
        }
    else:
        output = aux(idx_override=idx, **common)
    gradients_tuple = torch.autograd.grad(
        output["alignment"],
        tuple(leaves[name] for name in leaves),
        allow_unused=True,
        retain_graph=True,
    )
    gradients = dict(zip(leaves, gradients_tuple))
    budget_gradients = torch.autograd.grad(
        output["linear_sum"].sum(),
        (leaves[router_name],),
        allow_unused=True,
    )
    return output, gradients, budget_gradients, leaves


def _run_reference(
    base: Mapping[str, torch.Tensor],
    *,
    feature_map: str,
    loss_type: str,
    work_dtype=torch.float64,
    operand_dtype=None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
    leaves = _make_leaves(
        base,
        dtype=work_dtype,
        device="cpu",
    )
    alignment = _reference_alignment(
        leaves, operand_dtype=operand_dtype,
        feature_map=feature_map,
        loss_type=loss_type,
        idx=base["idx"],
    )
    gradients_tuple = torch.autograd.grad(
        alignment,
        tuple(leaves[name] for name in leaves),
        allow_unused=True,
    )
    return alignment, dict(zip(leaves, gradients_tuple))


def _reference_pair(base, *, feature_map, loss_type, storage_dtype):
    expected, gradients = _run_reference(base, feature_map=feature_map, loss_type=loss_type)
    baseline = _run_reference(
        base, feature_map=feature_map, loss_type=loss_type, work_dtype=torch.float32,
        operand_dtype=torch.float32 if storage_dtype == torch.float64 else storage_dtype,
    )
    return expected, gradients, baseline


def _snapshot_for_reference(
    leaves: Mapping[str, torch.Tensor],
    idx: torch.Tensor,
) -> dict[str, torch.Tensor]:
    snapshot = {
        name: leaves[name].detach().cpu().double()
        for name in leaves
    }
    snapshot["idx"] = idx.detach().cpu()
    return snapshot


def _assert_all_finite(
    output: Mapping[str, torch.Tensor],
    gradients: Mapping[str, torch.Tensor | None],
) -> None:
    for name, value in output.items():
        assert torch.isfinite(value).all(), f"nonfinite output {name}: {value}"
    for name, gradient in gradients.items():
        if gradient is not None:
            assert torch.isfinite(gradient).all(), (
                f"nonfinite gradient {name}: {gradient}"
            )


def _assert_value_and_gradients_close(
    precision_policy, baseline,
    *,
    actual_value: torch.Tensor,
    actual_gradients: Mapping[str, torch.Tensor | None],
    expected_value: torch.Tensor,
    expected_gradients: Mapping[str, torch.Tensor | None],
    rtol: float,
    atol: float,
) -> None:
    base_value, base_gradients = baseline
    precision_policy.assert_close(
        actual_value.detach().cpu().double(), expected_value.detach().double(),
        baseline=base_value.detach().double(), kind="forward",
    )
    torch.testing.assert_close(
        actual_value.detach().cpu().double(),
        expected_value.detach().cpu().double(),
        rtol=rtol,
        atol=atol,
    )
    assert actual_gradients.keys() == expected_gradients.keys()
    for name in actual_gradients:
        got = actual_gradients[name]
        want = expected_gradients[name]
        if got is None and want is None:
            continue
        if got is None:
            got = torch.zeros_like(want)
        if want is None:
            want = torch.zeros_like(got)
        low = base_gradients[name]
        precision_policy.assert_close(
            got.detach().cpu().double(), want.detach().cpu().double(),
            baseline=torch.zeros_like(want).cpu() if low is None else low.to(got.dtype),
            kind="backward", msg=lambda detail: f"{name}: {detail}",
        )
        torch.testing.assert_close(
            got.detach().cpu().double(),
            want.detach().cpu().double(),
            rtol=rtol,
            atol=atol,
            msg=lambda message, input_name=name: (
                f"gradient mismatch for {input_name}\n{message}"
            ),
        )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("key_layout", KEY_LAYOUTS)
@pytest.mark.parametrize("decay_case", DECAY_CASES)
@pytest.mark.parametrize("router_case", ROUTER_CASES)
@pytest.mark.parametrize("index_case", INDEX_CASES)
def test_aux_forward_fp64_causal_router_decay_matrix_matches_oracle(precision_policy,
    monkeypatch: pytest.MonkeyPatch,
    feature_map: str,
    key_layout: str,
    decay_case: str,
    router_case: str,
    index_case: str,
) -> None:
    """Primary FP64 value/all-gradient oracle over causal/router/decay axes."""

    base = _make_base_case(
        feature_map=feature_map,
        key_layout=key_layout,
        feature_case="ordinary",
        decay_case=decay_case,
        router_case=router_case,
        index_case=index_case,
    )
    output, gradients, budget_gradients, _ = _run_forward(
        base,
        feature_map=feature_map,
        loss_type="mix_vs_quadratic_KL",
        dtype=torch.float64,
        device="cpu",
    )
    expected, expected_gradients, baseline = _reference_pair(
        base,
        feature_map=feature_map,
        loss_type="mix_vs_quadratic_KL",
        storage_dtype=gradients["q"].dtype,
    )

    _assert_all_finite(output, gradients)

    _assert_value_and_gradients_close(precision_policy, baseline,
        actual_value=output["alignment"],
        actual_gradients=gradients,
        expected_value=expected,
        expected_gradients=expected_gradients,
        rtol=5.0e-4,
        atol=3.0e-6,
    )
    expected_linear = (
        base["router_scores"] <= ROUTER_THRESHOLD
    ).to(torch.float32).reshape(BATCH, -1).sum(dim=1)
    torch.testing.assert_close(
        output["linear_sum"].detach(),
        expected_linear,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        output["token_count"].detach(),
        torch.full(
            (BATCH,),
            TOKENS * KV_HEADS,
            dtype=torch.float32,
        ),
        rtol=0.0,
        atol=0.0,
    )
    assert budget_gradients[0] is not None
    torch.testing.assert_close(
        budget_gradients[0],
        -torch.ones_like(budget_gradients[0]),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("key_layout", KEY_LAYOUTS)
@pytest.mark.parametrize(
    "feature_case",
    FEATURE_CASES[1:],
)
@pytest.mark.parametrize("decay_case", DECAY_CASES)
def test_aux_forward_fp64_feature_extremes_match_oracle(precision_policy,
    monkeypatch: pytest.MonkeyPatch,
    feature_map: str,
    key_layout: str,
    feature_case: str,
    decay_case: str,
) -> None:
    """Raw-dot overflow, disjoint maxima, and feature-underflow regressions."""

    base = _make_base_case(
        feature_map=feature_map,
        key_layout=key_layout,
        feature_case=feature_case,
        decay_case=decay_case,
        router_case="mixed",
        index_case="mixed_duplicate",
    )
    output, gradients, _, _ = _run_forward(
        base,
        feature_map=feature_map,
        loss_type="mix_vs_quadratic_KL",
        dtype=torch.float64,
        device="cpu",
    )
    expected, expected_gradients, baseline = _reference_pair(
        base,
        feature_map=feature_map,
        loss_type="mix_vs_quadratic_KL",
        storage_dtype=gradients["q"].dtype,
    )
    _assert_all_finite(output, gradients)

    _assert_value_and_gradients_close(precision_policy, baseline,
        actual_value=output["alignment"],
        actual_gradients=gradients,
        expected_value=expected,
        expected_gradients=expected_gradients,
        rtol=7.0e-4,
        atol=5.0e-6,
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("key_layout", KEY_LAYOUTS)
@pytest.mark.parametrize("feature_case", ("ordinary", "disjoint_maxima"))
@pytest.mark.parametrize("loss_type", ALIGNMENT_LOSS_TYPES)
def test_aux_forward_all_alignment_losses_ordinary_and_tail(precision_policy,
    monkeypatch: pytest.MonkeyPatch,
    feature_map: str,
    key_layout: str,
    feature_case: str,
    loss_type: str,
) -> None:
    """Every alignment objective gets ordinary and adversarial-tail F/B."""

    base = _make_base_case(
        feature_map=feature_map,
        key_layout=key_layout,
        feature_case=feature_case,
        decay_case="ordinary" if feature_case == "ordinary" else "steep",
        router_case="mixed",
        index_case="mixed_duplicate",
    )
    output, gradients, _, _ = _run_forward(
        base,
        feature_map=feature_map,
        loss_type=loss_type,
        dtype=torch.float64,
        device="cpu",
    )
    expected, expected_gradients, baseline = _reference_pair(
        base,
        feature_map=feature_map,
        loss_type=loss_type,
        storage_dtype=gradients["q"].dtype,
    )
    _assert_all_finite(output, gradients)

    _assert_value_and_gradients_close(precision_policy, baseline,
        actual_value=output["alignment"],
        actual_gradients=gradients,
        expected_value=expected,
        expected_gradients=expected_gradients,
        rtol=8.0e-4,
        atol=6.0e-6,
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize(
    "feature_case",
    ("disjoint_maxima", "all_negative_tail"),
)
@pytest.mark.parametrize("loss_type", ALIGNMENT_LOSS_TYPES)
def test_aux_forward_endpoint_routing_extreme_hkv_all_vjps_match_fp64(precision_policy,
    monkeypatch: pytest.MonkeyPatch,
    feature_map: str,
    feature_case: str,
    loss_type: str,
) -> None:
    """Exact router endpoints and physical Hkv keys cover every objective/VJP."""

    base = _make_base_case(
        feature_map=feature_map,
        key_layout="hkv",
        feature_case=feature_case,
        decay_case="steep",
        router_case="endpoints",
        index_case="mixed_duplicate",
    )
    assert base["k_preactivation"].shape[2] == KV_HEADS

    output, gradients, _, _ = _run_forward(
        base,
        feature_map=feature_map,
        loss_type=loss_type,
        dtype=torch.float64,
        device="cpu",
    )
    expected, expected_gradients, baseline = _reference_pair(
        base,
        feature_map=feature_map,
        loss_type=loss_type,
        storage_dtype=gradients["q"].dtype,
    )

    _assert_all_finite(output, gradients)

    _assert_value_and_gradients_close(precision_policy, baseline,
        actual_value=output["alignment"],
        actual_gradients=gradients,
        expected_value=expected,
        expected_gradients=expected_gradients,
        rtol=8.0e-4,
        atol=6.0e-6,
    )
    for name in ("q_preactivation", "k_preactivation"):
        gradient = gradients[name]
        assert gradient is not None
        assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("key_layout", KEY_LAYOUTS)
@pytest.mark.parametrize("feature_case", FEATURE_CASES)
@pytest.mark.parametrize("loss_type", ALIGNMENT_LOSS_TYPES)
def test_relu_aux_all_alignment_losses_extreme_fp64_vjp(precision_policy,
    monkeypatch: pytest.MonkeyPatch,
    key_layout: str,
    feature_case: str,
    loss_type: str,
) -> None:
    """ReLU kink, zero-mass, and large-tail cases get full value/all-VJP oracles."""

    base = _make_base_case(
        feature_map="relu",
        key_layout=key_layout,
        feature_case=feature_case,
        decay_case="ordinary" if feature_case == "ordinary" else "steep",
        router_case="mixed",
        index_case="mixed_duplicate",
    )
    output, gradients, _, _ = _run_forward(
        base,
        feature_map="relu",
        loss_type=loss_type,
        dtype=torch.float64,
        device="cpu",
    )
    expected, expected_gradients, baseline = _reference_pair(
        base,
        feature_map="relu",
        loss_type=loss_type,
        storage_dtype=gradients["q"].dtype,
    )
    _assert_all_finite(output, gradients)

    _assert_value_and_gradients_close(precision_policy, baseline,
        actual_value=output["alignment"],
        actual_gradients=gradients,
        expected_value=expected,
        expected_gradients=expected_gradients,
        rtol=8.0e-4,
        atol=6.0e-6,
    )

    for value_name, gradient_name in (
        ("q_preactivation", "q_preactivation"),
        ("k_preactivation", "k_preactivation"),
    ):
        inactive = base[value_name] <= 0.0
        gradient = gradients[gradient_name]
        assert gradient is not None
        assert torch.count_nonzero(gradient[inactive]) == 0
        if feature_case != "all_negative_tail":
            assert torch.count_nonzero(gradient) > 0


@pytest.mark.parametrize("loss_type", ALIGNMENT_LOSS_TYPES)
def test_relu_aux_all_linear_all_zero_features_matches_fp64_value_and_vjp(precision_policy,
    monkeypatch: pytest.MonkeyPatch,
    loss_type: str,
) -> None:
    """Joint regression for the exact all-linear zero-denominator state."""

    base = _make_base_case(
        feature_map="relu",
        key_layout="hkv",
        feature_case="all_negative_tail",
        decay_case="steep",
        router_case="mixed",
        index_case="mixed_duplicate",
    )
    base["q_preactivation"] = torch.full_like(
        base["q_preactivation"],
        -1.0,
    )
    base["k_preactivation"] = torch.full_like(
        base["k_preactivation"],
        -1.0,
    )
    base["router_scores"] = torch.zeros_like(base["router_scores"])
    base["router_logits"] = torch.full_like(base["router_logits"], -20.0)
    assert torch.count_nonzero(torch.relu(base["q_preactivation"])) == 0
    assert torch.count_nonzero(torch.relu(base["k_preactivation"])) == 0

    output, gradients, _, _ = _run_forward(
        base,
        feature_map="relu",
        loss_type=loss_type,
        dtype=torch.float64,
        device="cpu",
    )
    expected, expected_gradients, baseline = _reference_pair(
        base,
        feature_map="relu",
        loss_type=loss_type,
        storage_dtype=gradients["q"].dtype,
    )

    _assert_all_finite(output, gradients)

    _assert_value_and_gradients_close(precision_policy, baseline,
        actual_value=output["alignment"],
        actual_gradients=gradients,
        expected_value=expected,
        expected_gradients=expected_gradients,
        rtol=8.0e-4,
        atol=6.0e-6,
    )
    for name in ("q_preactivation", "k_preactivation"):
        gradient = gradients[name]
        assert gradient is not None
        assert torch.count_nonzero(gradient) == 0

    if loss_type == "mix_vs_quadratic_KL":
        torch.testing.assert_close(
            output["alignment"],
            torch.zeros_like(output["alignment"]),
            rtol=0.0,
            atol=0.0,
        )
        for gradient in gradients.values():
            if gradient is not None:
                assert torch.count_nonzero(gradient) == 0


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_aux_forward_strict_maps_reject_missing_preactivations(
    monkeypatch: pytest.MonkeyPatch,
    feature_map: str,
) -> None:
    """Strict positive maps must never silently fall back to the raw dot."""

    base = _make_base_case(
        feature_map=feature_map,
        key_layout="hkv",
        feature_case="ordinary",
        decay_case="ordinary",
        router_case="mixed",
        index_case="mixed_duplicate",
    )
    leaves = _make_leaves(
        base,
        dtype=torch.float64,
        device="cpu",
    )
    q_feature = _materialized_feature(
        leaves["q_preactivation"],
        feature_map,
    )
    k_feature = _materialized_feature(
        leaves["k_preactivation"],
        feature_map,
    )
    aux = AuxLoss(num_aux_queries=NUM_AUX_QUERIES, feature_map=feature_map)
    with pytest.raises(
        AssertionError,
        match="requires log-feature q/k preactivations",
    ):
        aux(
            q=leaves["q"],
            k=leaves["k"],
            q_feature=q_feature,
            k_feature=k_feature,
            logf_cumsum=leaves["logf_cumsum"],
            router_logits=base["router_logits"],
            linear_scale=LINEAR_SCALE,
            idx_override=base["idx"],
        )


CUDA_AVAILABLE = torch.cuda.is_available()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton")
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("key_layout", KEY_LAYOUTS)
@pytest.mark.parametrize("feature_case", FEATURE_CASES)
def test_aux_forward_cuda_bf16_triton_matches_fp64_oracle(precision_policy,
    monkeypatch: pytest.MonkeyPatch,
    feature_map: str,
    key_layout: str,
    feature_case: str,
) -> None:
    """Small BF16 end-to-end F/B through the actual custom Triton operator."""

    base = _make_base_case(
        feature_map=feature_map,
        key_layout=key_layout,
        feature_case=feature_case,
        decay_case="steep" if feature_case != "ordinary" else "ordinary",
        router_case="mixed",
        index_case="mixed_duplicate",
    )
    output, gradients, _, leaves = _run_forward(
        base,
        feature_map=feature_map,
        loss_type="mix_vs_quadratic_KL",
        dtype=torch.bfloat16,
        device="cuda",
        fused=True,
    )
    reference_base = _snapshot_for_reference(
        leaves,
        base["idx"],
    )
    expected, expected_gradients, baseline = _reference_pair(
        reference_base,
        feature_map=feature_map,
        loss_type="mix_vs_quadratic_KL",
        storage_dtype=gradients["q"].dtype,
    )
    _assert_all_finite(output, gradients)

    _assert_value_and_gradients_close(precision_policy, baseline,
        actual_value=output["alignment"],
        actual_gradients=gradients,
        expected_value=expected,
        expected_gradients=expected_gradients,
        rtol=6.0e-2,
        atol=6.0e-3,
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton")
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_aux_forward_cuda_triton_storage_dtype_smoke(precision_policy,
    monkeypatch: pytest.MonkeyPatch,
    feature_map: str,
) -> None:
    """FP32 storage supplements the production BF16 matrix."""

    base = _make_base_case(
        feature_map=feature_map,
        key_layout="hkv",
        feature_case="ordinary",
        decay_case="ordinary",
        router_case="mixed",
        index_case="mixed_duplicate",
    )
    output, gradients, _, leaves = _run_forward(
        base,
        feature_map=feature_map,
        loss_type="mix_vs_quadratic_KL",
        dtype=torch.float32,
        device="cuda",
        fused=True,
    )
    reference_base = _snapshot_for_reference(
        leaves,
        base["idx"],
    )
    expected, expected_gradients, baseline = _reference_pair(
        reference_base,
        feature_map=feature_map,
        loss_type="mix_vs_quadratic_KL",
        storage_dtype=gradients["q"].dtype,
    )
    _assert_all_finite(output, gradients)

    _assert_value_and_gradients_close(precision_policy, baseline,
        actual_value=output["alignment"],
        actual_gradients=gradients,
        expected_value=expected,
        expected_gradients=expected_gradients,
        rtol=5.0e-4,
        atol=3.0e-5,
    )


def test_exp_log_feature_vjp_large_common_offset_is_normalized_and_scale_free(precision_policy):
    """The VJP must not reuse a rounded FP32 forward log-normalizer."""

    gradients = []
    for scale in (1.0e-30, 1.0, 1.0e30):
        q = torch.full(
            (1, 1, 1, 1, 2),
            1.0e20,
            dtype=torch.float32,
            requires_grad=True,
        )
        k = torch.full(
            (1, 1, 1, 1, 2),
            1.0e20,
            dtype=torch.float32,
            requires_grad=True,
        )
        value = _log_feature_linear_eager(
            q,
            k,
            scale,
            "exp",
        )
        dq, dk = torch.autograd.grad(value.sum(), (q, k))

        assert torch.isfinite(value).all()
        torch.testing.assert_close(
            dq,
            torch.full_like(dq, 0.5),
            rtol=0.0,
            atol=1.0e-7,
        )
        torch.testing.assert_close(
            dk,
            torch.full_like(dk, 0.5),
            rtol=0.0,
            atol=1.0e-7,
        )
        for grad in (dq, dk):
            torch.testing.assert_close(grad, torch.full_like(grad, 0.5), rtol=0, atol=0)
        gradients.append((dq, dk))

    for dq, dk in gradients[1:]:
        torch.testing.assert_close(dq, gradients[0][0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(dk, gradients[0][1], rtol=0.0, atol=0.0)


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("sign", (-1.0, 1.0), ids=("negative", "positive"))
def test_cpu_log_feature_vjp_max_finite_cotangent_stays_finite(
    feature_map: str,
    sign: float,
):
    q = torch.zeros(
        (1, 1, 1, 1, 1),
        dtype=torch.float32,
        requires_grad=True,
    )
    k = torch.zeros_like(q, requires_grad=True)
    boundary = sign * torch.finfo(torch.float32).max
    upstream = torch.full((1, 1, 1, 1, 1), boundary)
    output = _log_feature_linear_eager(
        q,
        k,
        1.0,
        feature_map,
    )
    dq, dk = torch.autograd.grad(output, (q, k), upstream)

    assert torch.isfinite(dq).all() and torch.isfinite(dk).all()
    torch.testing.assert_close(
        dq,
        torch.full_like(dq, boundary),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        dk,
        torch.full_like(dk, boundary),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize(
    ("feature_map", "sign"),
    (("exp", -1.0), ("exp", 1.0), ("1+elu", -1.0)),
)
def test_cpu_same_sign_finite_fp32_limits_keep_unit_vjp(
    feature_map: str,
    sign: float,
):
    boundary = sign * torch.finfo(torch.float32).max
    q = torch.full(
        (1, 1, 1, 1, 1),
        boundary,
        dtype=torch.float32,
        requires_grad=True,
    )
    k = torch.full_like(q, boundary, requires_grad=True)
    output = _log_feature_linear_eager(
        q,
        k,
        1.0,
        feature_map,
    )
    dq, dk = torch.autograd.grad(output, (q, k), torch.ones_like(output))

    assert torch.isinf(output).all()
    assert bool((torch.signbit(output) == (sign < 0.0)).all())
    for gradient in (dq, dk):
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(
            gradient,
            torch.ones_like(gradient),
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("tail_gap", (79.5, 80.0, 80.5))
@pytest.mark.parametrize("sign", (-1.0, 1.0))
def test_cpu_max_finite_cotangent_straddles_product_switch(
    precision_policy,
    feature_map: str,
    tail_gap: float,
    sign: float,
):
    q = torch.tensor(
        [0.0, -tail_gap],
        dtype=torch.float32,
    ).reshape(1, 1, 1, 1, 2).requires_grad_(True)
    k = torch.zeros_like(q, requires_grad=True)
    upstream = torch.full(
        (1, 1, 1, 1, 1),
        sign * torch.finfo(torch.float32).max,
    )
    output = _log_feature_linear_eager(
        q,
        k,
        1.0,
        feature_map,
    )
    dq, dk = torch.autograd.grad(output, (q, k), upstream)

    weights = torch.softmax(
        torch.tensor([0.0, -tail_gap], dtype=torch.float64),
        dim=0,
    )
    oracle = (weights * float(upstream.item())).reshape_as(dq)
    expected = oracle.float()
    baseline = (weights.float() * upstream.item()).reshape_as(dq)
    for gradient in (dq, dk):
        precision_policy.assert_close(gradient.double(), oracle, baseline=baseline, kind="backward")
    for gradient in (dq, dk):
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient[..., 1]) == gradient[..., 1].numel()
        torch.testing.assert_close(
            gradient,
            expected,
            rtol=2.0e-5,
            atol=0.0,
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton")
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize(
    "reduction",
    ("tokens_into_dq", "queries_into_dk"),
)
def test_cuda_grouped_max_cotangents_cancel_without_reduction_overflow(
    feature_map: str,
    reduction: str,
):
    if reduction == "tokens_into_dq":
        query_count, token_count = 1, 4
    else:
        query_count, token_count = 4, 1
    q = torch.zeros(
        (1, query_count, 1, 1, 1),
        dtype=torch.float32,
        device="cuda",
        requires_grad=True,
    )
    k = torch.zeros(
        (1, token_count, 1, 1, 1),
        dtype=torch.float32,
        device="cuda",
        requires_grad=True,
    )
    boundary = torch.finfo(torch.float32).max
    signed = q.new_tensor([boundary, boundary, -boundary, -boundary])
    upstream = (
        signed.reshape(1, 1, 4, 1, 1)
        if reduction == "tokens_into_dq"
        else signed.reshape(1, 4, 1, 1, 1)
    )
    output = log_positive_feature_dot_from_preactivations(
        q,
        k,
        1.0,
        feature_map,
    )
    dq, dk = torch.autograd.grad(output, (q, k), upstream)
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all()

    if reduction == "tokens_into_dq":
        torch.testing.assert_close(dq, torch.zeros_like(dq), rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            dk.reshape(-1),
            signed,
            rtol=0.0,
            atol=0.0,
        )
    else:
        torch.testing.assert_close(dk, torch.zeros_like(dk), rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            dq.reshape(-1),
            signed,
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton")
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_cuda_broadcast_key_group_max_cotangents_cancel_in_base_gradient(
    feature_map: str,
):
    """The kernel must reduce q groups into a physical G=1 key."""

    group_count = 4
    q = torch.zeros(
        (1, 1, 1, group_count, 1),
        dtype=torch.float32,
        device="cuda",
        requires_grad=True,
    )
    k = torch.zeros(
        (1, 1, 1, 1, 1),
        dtype=torch.float32,
        device="cuda",
        requires_grad=True,
    )
    boundary = torch.finfo(torch.float32).max
    signed = q.new_tensor([boundary, boundary, -boundary, -boundary])
    upstream = signed.reshape(1, 1, 1, 1, group_count)

    output = log_positive_feature_dot_from_preactivations(
        q,
        k,
        1.0,
        feature_map,
    )
    dq, dk = torch.autograd.grad(output, (q, k), upstream)

    assert output.shape == (1, 1, 1, 1, group_count)
    assert torch.isfinite(output).all()
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all()
    torch.testing.assert_close(
        dq.reshape(-1),
        signed,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        dk,
        torch.zeros_like(dk),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize(
    ("cotangent_order", "device"),
    (
        pytest.param(
            "residual_first", "cuda", id="residual_first",
            marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton"),
        ),
        pytest.param(
            "residual_between", "cuda", id="residual_between",
            marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton"),
        ),
        pytest.param("residual_last", "cpu", id="residual_last"),
    ),
)
def test_broadcast_key_group_preserves_mixed_scale_residual(
    feature_map: str,
    cotangent_order: str,
    device: str,
):
    """A key gradient retains the unit term when the large terms cancel."""

    group_count = 4
    q = torch.zeros(
        (1, 1, 1, group_count, 1),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    k = torch.zeros(
        (1, 1, 1, 1, 1),
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )
    boundary = float(torch.finfo(torch.float32).max)
    # Full-range residual: max + 1 - max must recover the unit term.
    residual = 1.0
    values = {
        "residual_first": (residual, boundary, -boundary, 0.0),
        "residual_between": (boundary, residual, -boundary, 0.0),
        "residual_last": (boundary, -boundary, residual, 0.0),
    }[cotangent_order]
    signed = q.new_tensor(values)
    upstream = signed.reshape(1, 1, 1, 1, group_count)

    operation = (
        log_positive_feature_dot_from_preactivations
        if device == "cuda"
        else _log_feature_linear_eager
    )
    output = operation(
        q,
        k,
        1.0,
        feature_map,
    )
    dq, dk = torch.autograd.grad(output, (q, k), upstream)

    assert torch.isfinite(output).all()
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all()
    torch.testing.assert_close(
        dq.reshape(-1),
        signed,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        dk,
        torch.full_like(dk, residual),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_cpu_log_feature_vjp_large_cotangent_rescues_softmax_tail(
    precision_policy,
    feature_map: str,
):
    q = torch.tensor(
        [0.0, -110.0],
        dtype=torch.float32,
    ).reshape(1, 1, 1, 1, 2).requires_grad_(True)
    k = torch.zeros(
        (1, 1, 1, 1, 2),
        dtype=torch.float32,
        requires_grad=True,
    )
    upstream = torch.full((1, 1, 1, 1, 1), 1.0e38)
    actual = _log_feature_linear_eager(
        q,
        k,
        1.0,
        feature_map,
    )
    dq, dk = torch.autograd.grad(actual, (q, k), upstream)

    q64 = q.detach().double().requires_grad_(True)
    k64 = k.detach().double().requires_grad_(True)
    expected = torch.logsumexp(
        _log_feature(q64, feature_map)[:, :, None]
        + _log_feature(k64, feature_map)[:, None],
        dim=-1,
    )
    expected_dq, expected_dk = torch.autograd.grad(
        expected,
        (q64, k64),
        upstream.double(),
    )
    weights = torch.softmax(_log_feature(q.detach(), feature_map) + _log_feature(k.detach(), feature_map), -1)
    for gradient, target in ((dq, expected_dq), (dk, expected_dk)):
        precision_policy.assert_close(gradient.double(), target, baseline=weights * upstream, kind="backward")
    for got, want in (
        (dq[..., 1], expected_dq.float()[..., 1]),
        (dk[..., 1], expected_dk.float()[..., 1]),
    ):
        assert torch.count_nonzero(want) == want.numel()
        assert torch.count_nonzero(got) == got.numel()
        torch.testing.assert_close(got, want, rtol=2e-5, atol=0.0)


@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("qk_norm", (False, True), ids=("raw-qk", "qk-norm"))
def test_ark_layer_wires_strict_aux_feature_map_and_preactivations(
    monkeypatch: pytest.MonkeyPatch,
    feature_map: str,
    qk_norm: bool,
) -> None:
    """Exercise the real layer-to-AuxLoss handoff through grouped normalization."""

    from fla.models.ark.configuration_ark import ArkConfig
    from fla.models.ark.modeling_ark import ArkBlock

    config = ArkConfig(
        hidden_size=8,
        hidden_ratio=2,
        num_hidden_layers=1,
        num_heads=2,
        num_kv_heads=1,
        num_state_heads=1,
        head_qk_dim=4,
        head_v_dim=4,
        feature_map=feature_map,
        qk_norm=qk_norm,
        use_output_gate=False,
        alignment_weight=1.0,
        num_aux_queries=2,
        fuse_norm=False,
        fuse_swiglu=False,
    )
    if not CUDA_AVAILABLE:
        pytest.skip("the FLA QK-normalization operator requires CUDA")
    device = "cuda"
    layer = ArkBlock(config, 0).attn.to(device)
    layer.train()
    layer.set_metrics_enabled(router_stats=False)

    assert layer.aux_loss.feature_map == feature_map

    projected: dict[str, torch.Tensor] = {}
    normalized: dict[str, torch.Tensor] = {}
    import fla.ops.ark.projections as projection_module
    original_prepare_qkv_features = projection_module._prepare_qkv_features

    def capture_prepare_qkv_features(owner, packed):
        values = original_prepare_qkv_features(owner, packed)
        projected["q_lin"] = values[3]
        projected["k_lin"] = values[4]
        return values

    class AuxCallCaptured(RuntimeError):
        pass

    received: dict[str, object] = {}

    def capture_aux_call(**kwargs):
        received.update(kwargs)
        raise AuxCallCaptured

    monkeypatch.setattr(projection_module, "_prepare_qkv_features", capture_prepare_qkv_features)
    monkeypatch.setattr(layer.aux_loss, "forward", capture_aux_call)
    # Grouped normalization calls the shared operator, not Module.forward.
    if qk_norm:
        import fla.ops.ark.qk_normalization as normalization_module
        original_norm = normalization_module.qk_norm
        def capture_norm(*args, **kwargs):
            values = original_norm(*args, **kwargs)
            normalized.update(q_lin=values[0], k_lin=values[1])
            return values
        monkeypatch.setattr(normalization_module, "qk_norm", capture_norm)

    hidden = torch.randn(
        (1, 64, config.hidden_size),
        generator=torch.Generator().manual_seed(96731),
        dtype=torch.float32,
    ).to(device)
    with pytest.raises(AuxCallCaptured):
        layer(hidden, use_cache=False)

    expected = normalized if qk_norm else projected
    assert received["q_feature"] is None
    assert received["k_feature"] is None
    assert received["q_feature_preactivation"] is expected["q_lin"]
    assert received["k_feature_preactivation"] is expected["k_lin"]
    assert received["q_feature_preactivation"].requires_grad
    assert received["k_feature_preactivation"].requires_grad


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for the real layer")
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("qk_norm", (False, True), ids=("raw-qk", "qk-norm"))
def test_ark_strict_layer_active_aux_vjp_crosses_feature_map(
    monkeypatch: pytest.MonkeyPatch,
    feature_map: str,
    qk_norm: bool,
) -> None:
    """A real stable layer must carry the active aux VJP into its inputs."""

    from fla.models.ark.configuration_ark import ArkConfig
    from fla.models.ark.modeling_ark import ArkBlock

    config = ArkConfig(
        hidden_size=32,
        hidden_ratio=2,
        num_hidden_layers=1,
        num_heads=2,
        num_kv_heads=1,
        num_state_heads=1,
        head_qk_dim=16,
        head_v_dim=16,
        feature_map=feature_map,
        lora_rank_q=4,
        lora_rank_k=4,
        qk_norm=qk_norm,
        use_output_gate=False,
        alignment_weight=1.0,
        num_aux_queries=4,
        fuse_norm=False,
        fuse_swiglu=False,
        detach_inputs_for_aux_loss=False,
    )
    layer = ArkBlock(config, 0).attn.cuda().float()
    layer.train()
    layer.set_metrics_enabled(router_stats=False)

    received: dict[str, object] = {}
    original_aux_forward = layer.aux_loss.forward

    def observe_aux_forward(**kwargs):
        received.update(kwargs)
        return original_aux_forward(**kwargs)

    monkeypatch.setattr(layer.aux_loss, "forward", observe_aux_forward)
    hidden = torch.randn(
        (1, 64, config.hidden_size),
        generator=torch.Generator(device="cuda").manual_seed(
            73119
            + FEATURE_MAPS.index(feature_map)
            + 10 * int(qk_norm)
        ),
        dtype=torch.float32,
        device="cuda",
        requires_grad=True,
    )

    # Exercise production BF16 activations; retain FP32 parameters and leaves
    # while exercising the real mixed-precision training forward.
    with torch.autocast(
        "cuda", dtype=torch.bfloat16
    ):
        _, _, _, aux_losses = layer(hidden, use_cache=False)
    assert aux_losses is not None
    alignment = aux_losses["alignment"]
    assert torch.isfinite(alignment)

    q_preactivation = received["q_feature_preactivation"]
    k_preactivation = received["k_feature_preactivation"]
    router_logits = received["router_logits"]
    assert isinstance(q_preactivation, torch.Tensor)
    assert isinstance(k_preactivation, torch.Tensor)
    assert q_preactivation.requires_grad
    assert k_preactivation.requires_grad
    assert isinstance(router_logits, torch.Tensor)
    assert router_logits.requires_grad
    assert k_preactivation.shape[2] == config.num_kv_heads

    dq, dk, dz, dhidden = torch.autograd.grad(
        alignment,
        (q_preactivation, k_preactivation, router_logits, hidden),
    )
    for gradient in (dq, dk, dz, dhidden):
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) > 0


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for the real layer")
@pytest.mark.parametrize("feature_map", ("1+elu", "relu"))
def test_ark_detached_auxiliary_gradient_updates_only_router_projection(
    feature_map: str,
) -> None:
    """Strict detach cuts features, decay, hidden input, and upstream graph."""

    from fla.models.ark.configuration_ark import ArkConfig
    from fla.models.ark.modeling_ark import ArkBlock

    config = ArkConfig(
        hidden_size=32,
        hidden_ratio=2,
        num_hidden_layers=1,
        num_heads=2,
        num_kv_heads=1,
        num_state_heads=1,
        head_qk_dim=16,
        head_v_dim=16,
        feature_map=feature_map,
        lora_rank_q=4,
        lora_rank_k=4,
        qk_norm=True,
        router_bias=True,
        use_output_gate=True,
        alignment_weight=1.0,
        num_aux_queries=4,
        fuse_norm=False,
        fuse_swiglu=False,
    )
    layer = ArkBlock(config, 0).attn.cuda().float().train()
    layer.set_metrics_enabled(router_stats=False)
    hidden = torch.randn(
        (1, 64, config.hidden_size),
        generator=torch.Generator(device="cuda").manual_seed(20260816),
        dtype=torch.float32,
        device="cuda",
        requires_grad=True,
    )
    aux_idx_all = torch.tensor(
        [[[3, 19, 35, 51]]], device="cuda", dtype=torch.long
    )

    # Use the supported BF16 matrix-prefill path, with FP32 gradient leaves.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, _, _, aux_losses = layer(
            hidden,
            use_cache=False,
            aux_idx_all=aux_idx_all,
        )
    assert aux_losses is not None
    objective = aux_losses["alignment"].float().sum()
    objective = objective + 1e-3 * aux_losses["linear_sum"].float().sum()
    objective.backward()

    router_parameter_names = {"input_proj.router_proj.weight", "input_proj.router_proj.bias"}
    for name, parameter in layer.named_parameters():
        grad = parameter.grad
        if name in router_parameter_names:
            assert grad is not None, name
            assert torch.isfinite(grad).all(), name
            assert grad.abs().sum() > 0, name
        else:
            assert grad is None or torch.count_nonzero(grad) == 0, name
    assert hidden.grad is None or torch.count_nonzero(hidden.grad) == 0


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for the real layer")
def test_ark_relu_all_linear_zero_mass_end_to_end_zero_extends_vjp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real layer handles the exact all-linear, no-feature, no-attention edge."""

    import fla.ops.ark.attention as attention_module
    from fla.models.ark.configuration_ark import ArkConfig
    from fla.models.ark.modeling_ark import ArkBlock

    # This edge case exercises log-state zero extension for direct ReLU
    # log-features.
    config = ArkConfig(
        hidden_size=32,
        hidden_ratio=2,
        num_hidden_layers=1,
        num_heads=2,
        num_kv_heads=1,
        num_state_heads=1,
        head_qk_dim=16,
        head_v_dim=16,
        feature_map="relu",
        qk_norm=False,
        use_output_gate=False,
        router_threshold=0.5,
        alignment_weight=0.0,
        num_aux_queries=4,
        fuse_norm=False,
        fuse_swiglu=False,
    )
    layer = ArkBlock(config, 0).attn.cuda().float()
    layer.eval()
    layer.set_metrics_enabled(router_stats=False)

    projected: dict[str, torch.Tensor] = {}
    observed: dict[str, torch.Tensor] = {}
    import fla.ops.ark.projections as projection_module
    original_prepare_qkv_features = projection_module._prepare_qkv_features
    original_decay_prefix = attention_module.log_decay_prefix
    original_forward = attention_module._attention_forward
    original_log_prefill = attention_module.normalized_ark_log_feature_prefill

    def controlled_prepare_qkv_features(owner, packed):
        q, k, v, q_linear_source, k_linear_source = original_prepare_qkv_features(
            owner, packed
        )
        # Strict negativity avoids conflating this incident with ReLU's kink.
        q_linear = -q_linear_source.abs() - 0.25
        k_linear = -k_linear_source.abs() - 0.25
        projected.update(
            q_attn=q,
            k_attn=k,
            value=v,
            q_linear=q_linear,
            k_linear=k_linear,
        )
        return q, k, v, q_linear, k_linear

    def all_linear_logits(module, args, outputs):
        logits = torch.full_like(outputs["router_proj"], -torch.inf)
        observed["router_scores"] = torch.zeros_like(logits)
        return {**outputs, "router_proj": logits}

    def observe_decay_prefix(*args, **kwargs):
        result = original_decay_prefix(*args, **kwargs)
        observed["raw_gate"] = result.log_decay
        return result

    def observe_forward(*args, **kwargs):
        result = original_forward(*args, **kwargs)
        sparse, recurrent = result[3]
        observed["attention_mean"] = recurrent.attention_mean
        observed["attention_log"] = recurrent.attention_log
        observed.update(log_q_log=recurrent.q_log, log_k_log=recurrent.k_log,
                        log_route=recurrent.route,
                        log_attention_mean=recurrent.attention_mean,
                        log_attention_log_mass=recurrent.attention_log,
                        strict_positive=kwargs["strict_positive"])
        return result

    monkeypatch.setattr(projection_module, "_prepare_qkv_features", controlled_prepare_qkv_features)
    layer.input_proj.register_forward_hook(all_linear_logits)
    monkeypatch.setattr(attention_module, "log_decay_prefix", observe_decay_prefix)
    monkeypatch.setattr(attention_module, "_attention_forward", observe_forward)

    generator = torch.Generator(device="cuda").manual_seed(88431)
    hidden = torch.randn(
        (1, 64, config.hidden_size),
        generator=generator,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )
    # Autocast supplies BF16 values to matrix prefill without weakening the
    # exact zero-mass/zero-gradient assertions below.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output, attentions, cache, aux_losses = layer(hidden, use_cache=False)

    assert attentions is None
    assert cache is None
    assert aux_losses is None
    assert bool((projected["q_linear"] < 0.0).all())
    assert bool((projected["k_linear"] < 0.0).all())
    assert torch.isneginf(observed["log_q_log"]).all()
    assert torch.isneginf(observed["log_k_log"]).all()
    assert observed["strict_positive"] is False
    assert not bool((observed["router_scores"] > config.router_threshold).any())
    assert bool(observed["log_route"].all())
    assert torch.count_nonzero(observed["attention_mean"]) == 0
    assert torch.isneginf(observed["attention_log"]).all()
    assert observed["log_attention_mean"] is observed["attention_mean"]
    assert observed["log_attention_log_mass"] is observed["attention_log"]
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, torch.zeros_like(output), rtol=0.0, atol=0.0)

    upstream = torch.randn(
        output.shape,
        generator=generator,
        device=output.device,
        dtype=output.dtype,
    )
    targets = (
        projected["q_linear"],
        projected["k_linear"],
        projected["q_attn"],
        projected["k_attn"],
        projected["value"],
        observed["raw_gate"],
        hidden,
        layer.input_proj.q_proj.weight,
        layer.input_proj.k_proj.weight,
        layer.input_proj.v_proj.weight,
        layer.input_proj.f_proj.weight,
        layer.input_proj.f_proj.bias,
        layer.o_norm.weight,
        layer.o_proj.get_submodule("output").weight,
    )
    gradients = torch.autograd.grad(
        torch.sum(output * upstream),
        targets,
    )
    for name, gradient in zip(
        (
            "dq_linear",
            "dk_linear",
            "dq_attention",
            "dk_attention",
            "dv",
            "dgate",
            "dhidden",
            "dq_proj",
            "dk_proj",
            "dv_proj",
            "df_proj",
            "df_bias",
            "do_norm",
            "do_proj",
        ),
        gradients,
    ):
        assert torch.isfinite(gradient).all(), f"{name} is non-finite"
        assert torch.count_nonzero(gradient) == 0, f"{name} is not exactly zero"

    sparse_mean = observed["attention_mean"].detach().requires_grad_()
    sparse_log = observed["attention_log"].detach().requires_grad_()
    matrix_output = original_log_prefill(
        q_log=observed["log_q_log"].detach(), k_log=observed["log_k_log"].detach(),
        v=projected["value"].detach(), raw_gate=observed["raw_gate"].detach(),
        route=observed["log_route"], attention_mean=sparse_mean,
        attention_log_mass=sparse_log, scale=layer.linear_scale, strict_positive=False,
    )
    for gradient in torch.autograd.grad(matrix_output.sum(), (sparse_mean, sparse_log)):
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) == 0


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton")
@pytest.mark.parametrize("feature_map", ALL_FEATURE_MAPS)
@pytest.mark.parametrize("loss_type", ALIGNMENT_LOSS_TYPES)
def test_aux_forward_cuda_alignment_matches_fp64(precision_policy,
    monkeypatch: pytest.MonkeyPatch,
    feature_map: str,
    loss_type: str,
) -> None:
    """The production objective and every feature map preserve all CUDA VJPs."""
    base = _make_base_case(
        feature_map=feature_map,
        key_layout="hkv",
        feature_case="disjoint_maxima",
        decay_case="steep",
        router_case="mixed",
        index_case="mixed_duplicate",
    )
    output, gradients, _, leaves = _run_forward(
        base,
        feature_map=feature_map,
        loss_type=loss_type,
        dtype=torch.bfloat16,
        device="cuda",
        fused=True,
    )
    expected, expected_gradients, baseline = _reference_pair(
        _snapshot_for_reference(leaves, base["idx"]),
        feature_map=feature_map,
        loss_type=loss_type,
        storage_dtype=gradients["q"].dtype,
    )
    _assert_all_finite(output, gradients)

    _assert_value_and_gradients_close(precision_policy, baseline,
        actual_value=output["alignment"],
        actual_gradients=gradients,
        expected_value=expected,
        expected_gradients=expected_gradients,
        rtol=6.0e-2,
        atol=6.0e-3,
    )


def _assert_production_aux_reference(
    inputs, idx, feature_map, actual, gradients, precision_policy, *, budget=False,
):
    """Check the existing candidate run without repeating it.

    Independent eager contractions cover all sampled queries and eligible keys.
    Process one batch item at a time to bound FP64 reference memory. The baseline-budget
    baseline uses BF16 contractions/storage and FP32 normalization; all numerical
    assertions, including future production-shape tests, must use the selected
    precision policy. Reference work stays outside kernel timing/peak accounting.
    """
    batch, tokens, heads, dim = inputs[0].shape
    kv_heads = inputs[1].shape[2]
    groups = heads // kv_heads

    def reference(b, low_precision):
        leaves = tuple(
            x[b:b + 1].detach().to(x.dtype if low_precision else torch.float64)
            .requires_grad_(True) for x in inputs
        )
        q, k, qp, kp, decay, router_logits = leaves
        selected = idx[b:b + 1]
        work_dtype = torch.float32 if low_precision else torch.float64
        qs = q[:, selected[0]].reshape(1, -1, kv_heads, groups, dim)
        # FP64 oracle and independently rounded BF16 eager baseline.
        att = torch.einsum("bqhgd,bthd->bqthg", qs, k).to(work_dtype) / math.sqrt(dim)
        def feature(x):
            if feature_map == "exp":
                return torch.exp(x)
            if feature_map == "1+elu":
                return torch.where(x >= 0, 1 + x, torch.exp(x))
            return torch.relu(x)
        qf = feature(qp[:, selected[0]].to(work_dtype))
        kf = feature(kp.to(work_dtype))
        if low_precision:
            qf, kf = qf.to(torch.bfloat16), kf.to(torch.bfloat16)
        lin = torch.einsum(
            "bqhgd,bthgd->bqthg", qf.reshape(1, -1, kv_heads, groups, dim),
            kf.unsqueeze(3).expand(-1, -1, -1, groups, -1),
        ).to(work_dtype) * dim**-0.5
        positive = lin > 0
        lin = torch.where(positive, torch.log(torch.where(positive, lin, 1.0)), -float("inf"))
        decay = decay.to(work_dtype).reshape(1, tokens, kv_heads, groups)
        delta = decay[:, selected[0]].unsqueeze(2) - decay.unsqueeze(1)
        causal = torch.arange(tokens, device=q.device)[None, None, :, None, None] <= selected[:, :, None, None, None]
        att = torch.where(causal, att + delta, -float("inf"))
        lin = torch.where(causal, lin + delta, -float("inf"))
        z = router_logits.to(work_dtype)
        scores, linear_scores = z.sigmoid(), (-z).sigmoid()
        alignment = _reference_loss(
            "mix_vs_quadratic_KL", scores[:, None, :, :, None],
            linear_scores[:, None, :, :, None], att, lin,
        )
        loss = alignment
        if budget:
            soft = linear_scores
            hard = (z <= 0).to(work_dtype)
            loss = loss + (soft + (hard - soft).detach()).mean()
        loss = loss / batch
        grads = torch.autograd.grad(loss, leaves)
        return loss.detach(), tuple(g.detach() for g in grads)

    expected_total = actual.new_zeros((), dtype=torch.float64)
    baseline_total = actual.new_zeros((), dtype=torch.float64)
    for b in range(batch):
        expected, expected_grads = reference(b, False)
        baseline, baseline_grads = reference(b, True)
        expected_total += expected
        baseline_total += baseline
        for name, got, want, base in zip(
            (*GRADIENT_INPUTS[:-1], "router_logits"), gradients, expected_grads, baseline_grads,
        ):
            precision_policy.assert_close(
                got[b:b + 1].double(), want.double(), kind="backward",
                baseline=base.double(), msg=lambda detail, name=name: f"{feature_map} {name}: {detail}",
            )
        del expected_grads, baseline_grads
    precision_policy.assert_close(
        actual.detach().double(), expected_total, kind="forward", baseline=baseline_total,
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton")
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
def test_aux_forward_production_shape_stable_fused(
    feature_map: str, precision_policy,
) -> None:
    """Run stable fused aux at task Q/T/H/G/D with QK-normalized inputs."""


    B, T, Hkv, G, D, Q = 1, 8192, 4, 8, 128, 10
    Hq = Hkv * G
    device = torch.device("cuda")
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(
        98101 + FEATURE_MAPS.index(feature_map)
    )

    def normal(shape, scale=1.0):
        return (
            scale
            * torch.randn(
                shape,
                generator=generator,
                device=device,
                dtype=dtype,
            )
        ).requires_grad_(True)

    q = normal((B, T, Hq, D), 0.75)
    k = normal((B, T, Hkv, D), 0.75)
    q_preactivation = normal((B, T, Hq, D), 0.75)
    k_preactivation = normal((B, T, Hkv, D), 0.75)
    q_feature = _materialized_feature(q_preactivation, feature_map)
    k_feature = _materialized_feature(k_preactivation, feature_map)
    logf_step = -(
        0.002
        + 0.004
        * torch.rand(
            (B, T, Hq),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
    )
    logf_cumsum = logf_step.cumsum(dim=1).detach().requires_grad_(True)
    router_logits = normal((B, T, Hkv), 0.75)
    idx = torch.linspace(
        0,
        T - 1,
        Q,
        device=device,
        dtype=torch.float32,
    ).round().to(torch.int64).reshape(B, Q)

    aux = AuxLoss(
        detach_inputs_for_aux_loss=False,
        num_aux_queries=Q,
        feature_map=feature_map,
    ).to(device)
    with auxiliary_dispatch_spy() as dispatch:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = aux(
            q=q,
            k=k,
            q_feature=None,
            k_feature=None,
            q_feature_preactivation=q_preactivation,
            k_feature_preactivation=k_preactivation,
            logf_cumsum=logf_cumsum,
            router_logits=router_logits,
            linear_scale=D**-0.5,
            idx_override=idx,
        )
        gradients = torch.autograd.grad(
            output["alignment"],
            (
                q,
                k,
                q_preactivation,
                k_preactivation,
                logf_cumsum,
                router_logits,
            ),
        )
        end.record()
        torch.cuda.synchronize()
        elapsed_ms = start.elapsed_time(end)
        peak_gib = torch.cuda.max_memory_allocated() / 2**30

        assert torch.isfinite(output["alignment"])
        for gradient in gradients:
            assert torch.isfinite(gradient).all()
            assert torch.count_nonzero(gradient) > 0
        assert auxiliary_dispatch_count(dispatch) == 1
    print(
        f"production_aux feature={feature_map} stable_fused elapsed_ms={elapsed_ms:.3f} "
        f"peak_gib={peak_gib:.3f}"
    )
    if _production_perf_enforced():
        assert elapsed_ms < PRODUCTION_STABLE_FUSED_MAX_MS, (
            f"{feature_map} stable fused cold production call took "
            f"{elapsed_ms:.3f} ms, limit {PRODUCTION_STABLE_FUSED_MAX_MS:.1f} ms"
        )
        assert peak_gib < PRODUCTION_STABLE_FUSED_MAX_PEAK_GIB, (
            f"{feature_map} stable fused cold production peak {peak_gib:.3f} GiB "
            f"exceeds {PRODUCTION_STABLE_FUSED_MAX_PEAK_GIB:.1f} GiB"
        )

    _assert_production_aux_reference(
        (q, k, q_preactivation, k_preactivation, logf_cumsum, router_logits),
        idx, feature_map, output["alignment"], gradients, precision_policy,
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton")
def test_aux_forward_relu_fused_production_shape(precision_policy) -> None:
    """Run ReLU's fused auxiliary path at the exact task shape."""


    B, T, Hkv, G, D, Q = 6, 8192, 4, 8, 128, 10
    Hq = Hkv * G
    device = torch.device("cuda")
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(98203)

    def normal(shape, scale=1.0):
        return (
            scale
            * torch.randn(
                shape,
                generator=generator,
                device=device,
                dtype=dtype,
            )
        ).requires_grad_(True)

    q = normal((B, T, Hq, D), 0.75)
    k = normal((B, T, Hkv, D), 0.75)
    q_preactivation = normal((B, T, Hq, D), 0.75)
    k_preactivation = normal((B, T, Hkv, D), 0.75)
    logf_step = -(
        0.002
        + 0.004
        * torch.rand(
            (B, T, Hq),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
    )
    logf_cumsum = logf_step.cumsum(dim=1).detach().requires_grad_(True)
    router_logits = normal((B, T, Hkv), 0.75)
    idx = torch.linspace(
        0,
        T - 1,
        Q,
        device=device,
        dtype=torch.float32,
    ).round().to(torch.int64).reshape(1, Q).expand(B, Q).contiguous()

    aux = AuxLoss(
        detach_inputs_for_aux_loss=False,
        num_aux_queries=Q,
        feature_map="relu",
    ).to(device)
    with auxiliary_dispatch_spy() as dispatch:

        def run_once():
            # Rematerialize the two small autograd frontiers so repeated warm
            # measurements do not retain or reuse a freed graph.
            q_feature = torch.relu(q_preactivation)
            k_feature = torch.relu(k_preactivation)
            output = aux(
                q=q,
                k=k,
                q_feature=q_feature,
                k_feature=k_feature,
                logf_cumsum=logf_cumsum,
                router_logits=router_logits,
                linear_scale=D**-0.5,
                idx_override=idx,
            )
            total = output["alignment"].float() + (
                output["linear_sum"].sum().float()
                / output["token_count"].sum().float()
            )
            gradients = torch.autograd.grad(
                total,
                (
                    q,
                    k,
                    q_preactivation,
                    k_preactivation,
                    logf_cumsum,
                    router_logits,
                ),
            )
            return output, total, gradients

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output, total, gradients = run_once()
        end.record()
        torch.cuda.synchronize()
        cold_ms = start.elapsed_time(end)

        assert auxiliary_dispatch_count(dispatch) == 1
        assert torch.isfinite(total)
        for gradient in gradients:
            assert torch.isfinite(gradient).all()
            assert torch.count_nonzero(gradient) > 0
        assert torch.count_nonzero(gradients[2][q_preactivation <= 0]) == 0
        assert torch.count_nonzero(gradients[3][k_preactivation <= 0]) == 0

        enforce_performance = _production_perf_enforced()
        warm_samples = []
        warm_count = 3 if enforce_performance else 1
        for _ in range(warm_count):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            warm_output, warm_total, warm_gradients = run_once()
            end.record()
            end.synchronize()
            warm_samples.append(start.elapsed_time(end))
            assert torch.isfinite(warm_total)
            for gradient in warm_gradients:
                assert torch.isfinite(gradient).all()
            del warm_output, warm_total, warm_gradients
        warm_ms = sorted(warm_samples)[len(warm_samples) // 2]
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        assert (
            auxiliary_dispatch_count(dispatch)
            == 1 + warm_count
        )
    print(
        f"production_aux feature=relu cold_ms={cold_ms:.3f} "
        f"warm_median_ms={warm_ms:.3f} warm_samples={warm_samples} "
        f"peak_gib={peak_gib:.3f}"
    )
    if enforce_performance:
        assert cold_ms < PRODUCTION_RELU_COLD_MAX_MS, (
            f"ReLU production cold call took {cold_ms:.3f} ms, limit "
            f"{PRODUCTION_RELU_COLD_MAX_MS:.1f} ms"
        )
        assert warm_ms < PRODUCTION_RELU_WARM_MAX_MS, (
            f"ReLU production warm fwd+bwd median {warm_ms:.3f} ms "
            f"exceeds {PRODUCTION_RELU_WARM_MAX_MS:.1f} ms"
        )
        assert peak_gib < PRODUCTION_RELU_MAX_PEAK_GIB, (
            f"ReLU production peak {peak_gib:.3f} GiB exceeds "
            f"{PRODUCTION_RELU_MAX_PEAK_GIB:.1f} GiB"
        )

    _assert_production_aux_reference(
        (q, k, q_preactivation, k_preactivation, logf_cumsum, router_logits),
        idx, "relu", total, gradients, precision_policy, budget=True,
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton")
@pytest.mark.parametrize("feature_map", FEATURE_MAPS)
@pytest.mark.parametrize("key_layout", KEY_LAYOUTS)
def test_aux_forward_cuda_strict_maps_dispatch_stable_fusion(precision_policy,
    feature_map: str,
    key_layout: str,
) -> None:
    """Strict maps must dispatch stable log-feature fused auxiliary v2."""


    with auxiliary_dispatch_spy() as dispatch:
        base = _make_base_case(
            feature_map=feature_map,
            key_layout=key_layout,
            feature_case="disjoint_maxima",
            decay_case="steep",
            router_case="mixed",
            index_case="mixed_duplicate",
        )
        output, gradients, budget_gradients, leaves = _run_forward(
            base,
            feature_map=feature_map,
            loss_type="mix_vs_quadratic_KL",
            dtype=torch.bfloat16,
            device="cuda",
            fused=True,
        )
        assert auxiliary_dispatch_count(dispatch) == 1
    assert output["linear_sum"].dtype == torch.float32
    torch.testing.assert_close(
        budget_gradients[0],
        (-leaves["router_logits"].double().sigmoid() * (-leaves["router_logits"].double()).sigmoid()).to(budget_gradients[0].dtype),
        rtol=0.0,
        atol=0.0,
    )

    reference_base = _snapshot_for_reference(leaves, base["idx"])
    expected, expected_gradients, baseline = _reference_pair(
        reference_base,
        feature_map=feature_map,
        loss_type="mix_vs_quadratic_KL",
        storage_dtype=gradients["q"].dtype,
    )
    _assert_all_finite(output, gradients)

    _assert_value_and_gradients_close(precision_policy, baseline,
        actual_value=output["alignment"],
        actual_gradients=gradients,
        expected_value=expected,
        expected_gradients=expected_gradients,
        rtol=6.0e-2,
        atol=6.0e-3,
    )
