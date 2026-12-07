"""Input, canonical-state, cotangent, and strict-branch validation."""

import torch
from fla.debug_utils import debug_enabled
from fla.debug_utils import debug_enabled as decode_validation_enabled
from fla.utils import host_cdiv, host_next_power_of_2
import triton
import triton.language as tl


@triton.jit(do_not_specialize=[
    "q_elements", "k_elements", "value_elements", "gate_elements", "route_elements",
])
def _log_feature_input_flags_kernel(
    q_log,
    k_log,
    value,
    raw_gate,
    route,
    flags,
    q_elements,
    k_elements,
    value_elements,
    gate_elements,
    route_elements,
    BLOCK: tl.constexpr,
):
    """Validate all content-bearing forward inputs in one device pass."""

    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)

    q_present = offsets < q_elements
    q_item = tl.load(q_log + offsets, mask=q_present, other=0.0)
    q_valid = (q_item == q_item) & (q_item != float("inf"))
    # All flags start at one. Valid blocks need no contended atomic write;
    # any failing block permanently clears its flag.
    block_valid_q = tl.min(tl.where(q_present, q_valid, True), axis=0)
    tl.atomic_min(flags + 0, 0, mask=(block_valid_q == 0))

    k_present = offsets < k_elements
    k_item = tl.load(k_log + offsets, mask=k_present, other=0.0)
    k_valid = (k_item == k_item) & (k_item != float("inf"))
    block_valid_k = tl.min(tl.where(k_present, k_valid, True), axis=0)
    tl.atomic_min(flags + 0, 0, mask=(block_valid_k == 0))

    value_present = offsets < value_elements
    value_item = tl.load(value + offsets, mask=value_present, other=0.0)
    value_valid = (value_item == value_item) & (tl.abs(value_item) != float("inf"))
    block_valid_value = tl.min(tl.where(value_present, value_valid, True), axis=0)
    tl.atomic_min(flags + 1, 0, mask=(block_valid_value == 0))

    gate_present = offsets < gate_elements
    gate_item = tl.load(raw_gate + offsets, mask=gate_present, other=0.0)
    gate_valid = (gate_item == gate_item) & (gate_item <= 0.0)
    block_valid_gate = tl.min(tl.where(gate_present, gate_valid, True), axis=0)
    tl.atomic_min(flags + 2, 0, mask=(block_valid_gate == 0))

    route_present = offsets < route_elements
    route_item = tl.load(route + offsets, mask=route_present, other=0.0)
    route_valid = (route_item == 0.0) | (route_item == 1.0)
    block_valid_route = tl.min(tl.where(route_present, route_valid, True), axis=0)
    tl.atomic_min(flags + 3, 0, mask=(block_valid_route == 0))


def _validate_log_feature_inputs(
    q_log: torch.Tensor,
    k_log: torch.Tensor,
    value: torch.Tensor,
    raw_gate: torch.Tensor,
    route: torch.Tensor,
    *,
    synchronous: bool,
) -> torch.Tensor | None:
    """Validate inputs and return initialized scratch for producer checks."""

    if not debug_enabled():
        return None
    values = (q_log, k_log, value, raw_gate, route)
    counts = tuple(item.numel() for item in values)
    # Four input flags plus one canonical-state flag share initialization.
    # The last slot is untouched by input validation and starts at one.
    flags = torch.ones((5,), device=q_log.device, dtype=torch.int32)
    block = 1024
    _log_feature_input_flags_kernel[(host_cdiv(max(counts), block),)](
        *values,
        flags,
        *counts,
        BLOCK=block,
        num_warps=4,
    )
    if synchronous:
        (
            log_valid,
            value_valid,
            gate_valid,
            route_valid,
            _,
        ) = tuple(bool(item) for item in flags.cpu().tolist())
        if not log_valid:
            raise ValueError("log features must contain only finite values or -inf")
        if not value_valid:
            raise ValueError("value must be finite")
        if not gate_valid:
            raise ValueError(
                "raw_gate must contain only nonpositive finite values or -inf"
            )
        if not route_valid:
            raise ValueError("route must be a hard binary mask")
        return flags[4]

    torch._assert_async(
        flags[0],
        "FP64-boundary Ark received a non-finite log-feature input; "
        "only finite values and structural -inf are valid",
    )
    torch._assert_async(
        flags[1],
        "value must be finite",
    )
    torch._assert_async(
        flags[2],
        "raw_gate must contain only nonpositive finite values or -inf",
    )
    torch._assert_async(
        flags[3],
        "route must be a hard binary mask",
    )
    return flags[4]


@triton.jit(do_not_specialize=["n0", "n1", "n2", "n3", "n4", "n5"])
def _all_finite_six_kernel(
    value0,
    value1,
    value2,
    value3,
    value4,
    value5,
    flag,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    BLOCK: tl.constexpr,
):
    """Reduce up to six contiguous tensors into one device-resident flag."""

    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    item0 = tl.load(value0 + offsets, mask=offsets < n0, other=0.0)
    item1 = tl.load(value1 + offsets, mask=offsets < n1, other=0.0)
    item2 = tl.load(value2 + offsets, mask=offsets < n2, other=0.0)
    item3 = tl.load(value3 + offsets, mask=offsets < n3, other=0.0)
    item4 = tl.load(value4 + offsets, mask=offsets < n4, other=0.0)
    item5 = tl.load(value5 + offsets, mask=offsets < n5, other=0.0)
    finite = (
        tl.where(
            offsets < n0,
            (item0 == item0) & (tl.abs(item0) != float("inf")),
            True,
        )
        & tl.where(
            offsets < n1,
            (item1 == item1) & (tl.abs(item1) != float("inf")),
            True,
        )
        & tl.where(
            offsets < n2,
            (item2 == item2) & (tl.abs(item2) != float("inf")),
            True,
        )
        & tl.where(
            offsets < n3,
            (item3 == item3) & (tl.abs(item3) != float("inf")),
            True,
        )
        & tl.where(
            offsets < n4,
            (item4 == item4) & (tl.abs(item4) != float("inf")),
            True,
        )
        & tl.where(
            offsets < n5,
            (item5 == item5) & (tl.abs(item5) != float("inf")),
            True,
        )
    )
    block_finite = tl.min(finite, axis=0)
    tl.atomic_min(flag, 0, mask=(block_finite == 0))


def _assert_finite_tensors_async(
    values: tuple[torch.Tensor, ...],
    message: str,
) -> tuple[torch.Tensor, ...]:
    """Validate up to six returned tensors without a device-to-host read."""

    if not 1 <= len(values) <= 6:
        raise ValueError("finite validation requires between one and six tensors")
    if not debug_enabled():
        return values
    contiguous = tuple(value.contiguous() for value in values)
    padded = contiguous + (contiguous[0],) * (6 - len(contiguous))
    counts = tuple(value.numel() for value in contiguous) + (0,) * (6 - len(contiguous))
    flag = torch.ones((), device=contiguous[0].device, dtype=torch.int32)
    block = 1024
    _all_finite_six_kernel[(host_cdiv(max(counts), block),)](
        *padded,
        flag,
        *counts,
        BLOCK=block,
        num_warps=4,
    )
    torch._assert_async(flag, message)
    return contiguous


@triton.jit(do_not_specialize=["T"])
def _strict_branch_chunk_summary_kernel(
    route,
    raw_gate,
    linear_log,
    summary,
    T,
    HQ: tl.constexpr,
    HS: tl.constexpr,
    BT: tl.constexpr,
    BG: tl.constexpr,
):
    """Summarize one route/reset chunk and its strict-log validity."""

    i_chunk = tl.program_id(0)
    row = tl.program_id(1)
    i_hs = row % HS
    i_b = row // HS
    group = tl.arange(0, BG)
    group_size: tl.constexpr = HQ // HS
    group_present = group < group_size
    query_head = i_hs * group_size + group
    alive = tl.full((1,), False, tl.int1)
    local_valid = tl.full((1,), True, tl.int1)
    entry_valid = tl.full((1,), True, tl.int1)
    entry_survives = tl.full((1,), True, tl.int1)
    token_lane = tl.arange(0, 1)

    for token_offset in tl.static_range(0, BT):
        token = i_chunk * BT + token_offset
        token_present = token < T
        routed = (
            tl.load(
                route + (i_b * T + token) * HS + i_hs + token_lane,
                mask=token_present,
                other=0,
            )
            != 0
        )
        gate = tl.load(
            raw_gate + (i_b * T + token) * HS + i_hs + token_lane,
            mask=token_present,
            other=0.0,
        )
        reset = token_present & (gate == -float("inf"))
        # An entry-live branch survives until (but not through) the first
        # reset. A route on the reset token starts the new epoch instead.
        check_entry = token_present & entry_survives & ~reset
        alive = tl.where(gate == -float("inf"), routed, alive | routed)
        log_value = tl.load(
            linear_log + (i_b * T + token) * HQ + query_head,
            mask=token_present & group_present,
            other=0.0,
        )
        finite = (log_value == log_value) & (tl.abs(log_value) != float("inf"))
        finite_all = tl.min(tl.where(group_present, finite, True), axis=0)
        local_valid &= (~alive) | finite_all
        entry_valid &= (~check_entry) | finite_all
        entry_survives &= ~reset

    has_reset = ~entry_survives
    packed = (
        local_valid.to(tl.int32)
        | (entry_valid.to(tl.int32) << 1)
        | (has_reset.to(tl.int32) << 2)
        | (alive.to(tl.int32) << 3)
    )
    chunks = tl.cdiv(T, BT)
    tl.store(summary + row * chunks + i_chunk + token_lane, packed)


@triton.jit(do_not_specialize=["CHUNKS"])
def _strict_branch_survival_flag_kernel(
    summary,
    flag,
    CHUNKS,
):
    """Scan exact chunk summaries and reduce the survival invariant."""

    row = tl.program_id(0)
    alive = tl.full((1,), False, tl.int1)
    valid = tl.full((1,), True, tl.int1)
    lane = tl.arange(0, 1)
    for i_chunk in tl.range(0, CHUNKS, loop_unroll_factor=1):
        packed = tl.load(summary + row * CHUNKS + i_chunk + lane)
        local_valid = (packed & 1) != 0
        entry_valid = (packed & 2) != 0
        has_reset = (packed & 4) != 0
        local_alive = (packed & 8) != 0
        valid &= local_valid & ((~alive) | entry_valid)
        alive = tl.where(has_reset, local_alive, alive | local_alive)
    tl.atomic_min(flag + lane, valid.to(tl.int32))


def _assert_strict_branch_survives_async(
    route: torch.Tensor,
    raw_gate: torch.Tensor,
    linear_log: torch.Tensor,
    *,
    layer_idx: int | None,
) -> None:
    """Enforce routed strict-branch survival without scan temporaries."""

    if not debug_enabled():
        return
    B, T, HS = route.shape
    HQ = linear_log.shape[2]
    group = HQ // HS
    block_group = max(16, host_next_power_of_2(group))
    chunks = host_cdiv(T, 64)
    summary = torch.empty(
        (B * HS, chunks),
        device=route.device,
        dtype=torch.int32,
    )
    flag = torch.ones((), device=route.device, dtype=torch.int32)
    _strict_branch_chunk_summary_kernel[(chunks, B * HS)](
        route,
        raw_gate,
        linear_log,
        summary,
        T,
        HQ=HQ,
        HS=HS,
        BT=64,
        BG=block_group,
        num_warps=1,
    )
    _strict_branch_survival_flag_kernel[(B * HS,)](
        summary,
        flag,
        chunks,
        num_warps=1,
    )
    torch._assert_async(
        flag,
        "log-state Ark erased a routed strict-positive linear "
        f"branch at layer={layer_idx}",
    )


@triton.jit
def _load_decode_validation_flat(
    x, offsets, n, shape: tl.constexpr, strides: tl.constexpr
):
    address = tl.full(offsets.shape, 0, tl.int64)
    index = offsets
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        address += (index % max(1, shape[axis])) * strides[axis]
        index //= max(1, shape[axis])
    return tl.load(x + address, mask=offsets < n, other=0)


@triton.jit
def _validate_decode_inputs_kernel(
    q,
    k,
    g,
    mean,
    log,
    NQ,
    NK,
    NG,
    NM,
    NL,
    QS: tl.constexpr,
    QD: tl.constexpr,
    KS: tl.constexpr,
    KD: tl.constexpr,
    GS: tl.constexpr,
    GD: tl.constexpr,
    MS: tl.constexpr,
    MD: tl.constexpr,
    LS: tl.constexpr,
    LD: tl.constexpr,
    V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    # A state-sized grid also checks much smaller tensors. Skip their empty
    # blocks, preserving all element masks and mandatory assertions.
    if tl.program_id(0).to(tl.int64) * BLOCK < NQ:
        a = _load_decode_validation_flat(q, i, NQ, QS, QD)
        tl.device_assert(
            tl.sum(((a != a) | (a == float("inf"))).to(tl.int32), 0) == 0,
            "query log-features must be finite or -inf",
        )
    if tl.program_id(0).to(tl.int64) * BLOCK < NK:
        b = _load_decode_validation_flat(k, i, NK, KS, KD)
        tl.device_assert(
            tl.sum(((b != b) | (b == float("inf"))).to(tl.int32), 0) == 0,
            "key log-features must be finite or -inf",
        )
    if tl.program_id(0).to(tl.int64) * BLOCK < NG:
        c = _load_decode_validation_flat(g, i, NG, GS, GD)
        tl.device_assert(
            tl.sum(((c != c) | (c > 0)).to(tl.int32), 0) == 0,
            "decode gate must be nonpositive finite or structural -inf",
        )
    if tl.program_id(0).to(tl.int64) * BLOCK < NL:
        log_item = _load_decode_validation_flat(log, i, NL, LS, LD)
        tl.device_assert(
            tl.sum(((log_item != log_item) | (log_item == float("inf"))).to(tl.int32), 0) == 0,
            "log-mass state must be finite or -inf",
        )
    if tl.program_id(0).to(tl.int64) * BLOCK < NM:
        m = _load_decode_validation_flat(mean, i, NM, MS, MD)
        ml = _load_decode_validation_flat(log, i // V, NL, LS, LD)
        tl.device_assert(
            tl.sum(((m != m) | (tl.abs(m) == float("inf"))).to(tl.int32), 0) == 0,
            "log-state mean must be finite",
        )
        tl.device_assert(
            tl.sum(((i < NM) & (ml == -float("inf")) & (m != 0)).to(tl.int32), 0) == 0,
            "log-state mean must be zero wherever log-mass is -inf",
        )


@triton.jit
def _validate_decode_outputs_kernel(
    out,
    mean,
    log,
    NO,
    NM,
    NL,
    OS: tl.constexpr,
    OD: tl.constexpr,
    MS: tl.constexpr,
    MD: tl.constexpr,
    LS: tl.constexpr,
    LD: tl.constexpr,
    V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if tl.program_id(0).to(tl.int64) * BLOCK < NO:
        o = _load_decode_validation_flat(out, i, NO, OS, OD)
        tl.device_assert(
            tl.sum(((o != o) | (tl.abs(o) == float("inf"))).to(tl.int32), 0) == 0,
            "log-state Ark decode produced a non-finite output",
        )
    if tl.program_id(0).to(tl.int64) * BLOCK < NL:
        log_item = _load_decode_validation_flat(log, i, NL, LS, LD)
        tl.device_assert(
            tl.sum(((log_item != log_item) | (log_item == float("inf"))).to(tl.int32), 0) == 0,
            "log-state Ark decode produced an invalid log-mass state",
        )
    if tl.program_id(0).to(tl.int64) * BLOCK < NM:
        m = _load_decode_validation_flat(mean, i, NM, MS, MD)
        ml = _load_decode_validation_flat(log, i // V, NL, LS, LD)
        tl.device_assert(
            tl.sum(((m != m) | (tl.abs(m) == float("inf"))).to(tl.int32), 0) == 0,
            "log-state Ark decode produced a non-finite mean state",
        )
        tl.device_assert(
            tl.sum(((i < NM) & (ml == -float("inf")) & (m != 0)).to(tl.int32), 0) == 0,
            "log-state Ark decode produced nonzero absent-state mean",
        )


def _validate_decode_inputs(q, k, g, mean, log):
    """Check input content in one pass, including strided and empty tensors.

    Each block checks its own disjoint logical elements. Any failing block
    raises the same device assertion as the previous global predicates.
    DEBUG_MODE controls whether this pass launches. Once enabled, debug=True
    keeps assertions active independently of TRITON_DEBUG. No storage is mutated.
    """
    if not decode_validation_enabled():
        return
    xs = (q, k, g, mean, log)
    _validate_decode_inputs_kernel[
        (host_cdiv(max(1, *(x.numel() for x in xs)), 1024),)
    ](
        *xs,
        *(x.numel() for x in xs),
        q.shape,
        q.stride(),
        k.shape,
        k.stride(),
        g.shape,
        g.stride(),
        mean.shape,
        mean.stride(),
        log.shape,
        log.stride(),
        max(1, mean.shape[-1]),
        1024,
        num_warps=4,
        debug=True,
    )


def _validate_decode_outputs(out, mean, log):
    """Check readout and canonical BF16/FP32 state after decode."""
    if not decode_validation_enabled():
        return
    xs = (out, mean, log)
    _validate_decode_outputs_kernel[
        (host_cdiv(max(1, *(x.numel() for x in xs)), 1024),)
    ](
        *xs,
        *(x.numel() for x in xs),
        out.shape,
        out.stride(),
        mean.shape,
        mean.stride(),
        log.shape,
        log.stride(),
        max(1, mean.shape[-1]),
        1024,
        num_warps=4,
        debug=True,
    )
