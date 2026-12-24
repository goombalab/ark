"""Gradient primitives for the matrix log-state prefill backward."""

import torch
import triton
import triton.language as tl


def _exclusive_cumsum(value: torch.Tensor) -> torch.Tensor:
    """Return a shifted prefix without inclusive-minus-self cancellation."""

    if value.shape[-1] == 0:
        return torch.cumsum(value, dim=-1)
    return torch.cat(
        (
            torch.zeros_like(value[..., :1]),
            torch.cumsum(value[..., :-1], dim=-1),
        ),
        dim=-1,
    )


@triton.jit(do_not_specialize=["T"])
def chunk_log_state_bwd_kernel_dv(
    summary_probability,
    local_bar_mean,
    grad_value,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BQ: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr, PREC:tl.constexpr="ieee",
):
    """Contract a chunk of summary value cotangents in IEEE FP32."""

    i_program = tl.program_id(0)
    value_tiles: tl.constexpr = tl.cdiv(V, BV)
    query_tiles: tl.constexpr = tl.cdiv(BT, BQ)
    i_v = i_program % value_tiles
    i_q = (i_program // value_tiles) % query_tiles
    i_bch = i_program // (value_tiles * query_tiles)
    chunks = tl.cdiv(T, BT)
    i_b = i_bch // (chunks * H)
    i_chunk = (i_bch // H) % chunks
    i_h = i_bch % H
    token_offset = i_q * BQ + tl.arange(0, BQ)
    token = i_chunk * BT + token_offset
    token_present = token < T
    feature = tl.arange(0, BD)
    feature_present = feature < D
    lane = i_v * BV + tl.arange(0, BV)
    lane_present = lane < V
    probability_offset = (
        (((i_b * chunks + i_chunk) * H + i_h) * BT + token_offset[:, None]) * D
        + feature[None, :]
    ).to(tl.int64)
    probability = tl.load(
        summary_probability + probability_offset,
        mask=token_present[:, None] & feature_present[None, :],
        other=0.0,
    ).to(tl.float32)
    state_offset = (((i_b * chunks + i_chunk) * H + i_h) * D + feature).to(tl.int64)
    state_mean_cotangent = tl.load(
        local_bar_mean + state_offset[:, None] * V + lane[None, :],
        mask=feature_present[:, None] & lane_present[None, :],
        other=0.0,
    ).to(tl.float32)
    if PREC == "bf16":
        value_cotangent = tl.dot(probability.to(tl.bfloat16), state_mean_cotangent.to(tl.bfloat16))
    else:
        value_cotangent = tl.dot(probability, state_mean_cotangent, input_precision=PREC)
    output_index = ((i_b.to(tl.int64) * T + token[:,None]) * H + i_h) * V + lane[None,:]
    tl.store(
        grad_value + output_index,
        value_cotangent,
        mask=token_present[:, None] & lane_present[None, :],
    )
