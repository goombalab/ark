# Ark log-state recurrence

Ark adapted this recurrence from FLA's [Gated Linear Attention (GLA) implementation](../../gla).

The public entry point remains `normalized_ark_log_feature_prefill`, exported by
this package. Inputs are log features; recurrent state is a per-feature
`(mean, log_mass)` pair. The forward and backward retain max-shifted,
nonpositive exponential arguments. The forward loads Q and K in their input
storage dtype. With BF16 Q, K and V, the forward score product uses TF32
operands. The chunk summary and backward score reconstruction use BF16×3.
The local dQ and dK products use round-to-nearest TF32, and the remaining
matrix products use BF16. Forward scores use IEEE FP32 products when either
log input is FP32 and TF32 for other mixed input types. The readout
uses BF16 value operands for BF16 values and IEEE
FP32 operands for FP32 values. Accumulation, recurrent state and normalization
use FP32. Backward reconstructs its derivative statistics separately.
Returned output storage follows the BF16 or FP32 value dtype.

## Prefill support matrix

Training and inference share the 64-token matrix forward. Training uses the
compensated matrix backward. There is no serial implementation or fallback.
Unsupported value dtypes, log-coordinate dtypes and devices raise hard errors
at the public entry point, including with `DEBUG_MODE=0`.

| Contract | Supported |
| --- | --- |
| GPU | NVIDIA CUDA SM90 (compute capability 9.0 / Hopper) only |
| Value tensor | BF16 or FP32; FP16 and FP64 values are rejected |
| Log Q/K at the public boundary | FP16, BF16 or FP32 inputs with in-kernel FP32 working precision |
| Raw decay | FP32, per state/KV head |
| State and normalization | FP32 |
| Execution | Inference, autograd training, CUDA Graph replay and `torch.compile` |
| Sequence | Positive length, internally padded to 64-token forward chunks |
| Heads | Positive query/state head counts; query count divisible by state count |
| Feature/value widths | Positive widths, with partial tiles masked |
| Layout | Public inputs may be noncontiguous; launchers materialize contiguous workspaces |
| CPU, ROCm, other CUDA architectures | Unsupported for this prefill; hard error |

These restrictions apply to log-state prefill, not independent reference
implementations, shared summary arithmetic, or the decode operators below.
Chunk-local decay prefixes, recurrent state, normalization and backward
working arithmetic use FP32.

## Organization

| File | Responsibility |
| --- | --- |
| `chunk.py` | Public boundary, padding, custom ops, autograd and blend integration |
| `chunk_fwd.py` | Matrix forward orchestration, FP32 decay prefixes and boundary-state propagation |
| `chunk_summary.py` | Stable summary construction using FP32 max shifts |
| `chunk_o.py` | Matrix QK construction, normalized output and blending |
| `chunk_bwd.py`, `chunk_bwd_kernels.py` | Matrix VJP boundary and compensated FP32 matrix VJP |
| `validation.py` | Numerical diagnostics enabled by `DEBUG_MODE=1` |
| `decode.py`, `decode_kernels.py` | Single-token execution |

Structural shape/dtype checks remain at the public boundary. Tensor-value
checks (nonfinite inputs, canonical states and cotangents) require
`DEBUG_MODE=1`; ordinary execution does not synchronize to inspect tensor data.

## Matrix computation

The forward constructs FP32 chunk-local decay prefixes and chunk-relative reset epochs, builds
stable chunk summaries, propagates boundary states, and constructs intra-chunk
QK weights. The matrix output combines boundary and intra-chunk contributions,
normalizes, and blends with retained attention. The forward saves seven state/decay tensors; it no longer returns empty slots
for serial coefficients or derivative workspaces. The internal custom-op names
include `matrix` so cached graphs from the previous output schema cannot be
reused with the new schema; the public Python entry point is unchanged.

### Scaling the 64×64 score matrix

Each chunk uses one 64×64 score product. The number of products is
independent of key values. Unrouted keys and missing features contribute
zero. For routed keys, define the following log offsets.

- Take the midpoint `h[d]` of the minimum and maximum finite log keys
  in each feature. Missing features contribute zero weight.
- Remove a per-key offset `r[j] = max_d (k[j,d] - h[d])`.
- Compute the remaining feature maximum `m[d] = max_j (k[j,d] - r[j])`.
- For each query use `u[i] = max_d (q[i,d] + m[d])`.

The matrix operands are `2^44 exp(q + m - u)` and `2^44 exp(k - r - m)`.
The exponents are nonpositive. The binary factors extend the range for
small products while leaving room for FP32 accumulation. The pair weight
carries another factor of `2^24` so a small exponential can multiply a
large score without first rounding to a subnormal. The incoming state
carries the same combined factor of `2^112`. A power-of-two row rescaling
removes it and adjusts the log mass before the value product.
The range remains finite. A feature far below the maxima can still
underflow, including when a later key sets the scale for a causal row.

A reverse scan sums gates from `j+1` through `i` directly. The kernel
masks future keys, unrouted keys and pairs crossing a reset before
taking a row maximum over the local log scales `u[i] + r[j] + decay[i,j]`
and the incoming state. Only then does it exponentiate the relative
scales. Decay never enters either matrix operand.

Backward reconstructs the same factors with compensated FP32 exponent
arithmetic and the high-accuracy tensor-core product. It reuses the
masked pair scales for both gradient contractions, including the
diagonal. There are no exception lists or retries. Forward divides by
the mass of the rounded value operands with correctly rounded FP32
division. Log mass uses FP32 weights and retains small tails with
`log1p`.

Launch tiling remains explicit in the stage launchers.
Changing these settings is a numerical and performance change: validate
required writes, benchmark complete operations in repeated paired trials,
then validate independent references and both precision policies. Do not add
alternative kernel families or forwarding layers for an isolated benchmark.

## Numerical validation limits

The support matrix is an execution contract, not a claim that every diagnostic
matches the removed FP32 serial algorithm's accuracy. At the serial-removal
revision, the migrated BF16 tests reported five strict failures: two per-query log-normalizer checks at `2e-5`, and
three gauge-shift checks at `3e-5`. Representative failures reproduce on the
pre-removal matrix implementation (`9a06645d`); the matrix kernels and summary
arithmetic were unchanged by that removal. That historical result predates the
FP64 decay-prefix update and is not a current failure count. Per-query log-mass
and gauge-shift tests remain necessary alongside output/state/gradient policy
checks; use results from the current revision to assess their status.

## In-place cached decode

Log-state `ArkAttention` decode updates its mean and log-mass tensors in place,
using the configured BF16 or FP32 recurrent storage and FP32 working arithmetic.
There is no second mean bank, state selector, or recurrent commit copy. A retained
head's unchanged means are not written. Reset/absent-mass handling and FP32
extreme-decay canonicalization still run.

Value CTAs own disjoint mean tiles but share log-mass inputs. The grouped retained
scan snapshots the contiguous `[B,Hs,K]` log masses into reusable scratch before
recurrence launches. This prevents a value CTA from reading another CTA's newly
written log mass. The snapshot is `1/V` the size of the mean tensor and adds no
kernel launch. One grouped algorithm serves all supported shapes.

The standalone `fused_decode_step_logstate` remains functional by default; pass
`inplace_state=True` to mutate its input state. In-place state must be contiguous,
BF16 or FP32, and disjoint from other inputs. Optional `log_mass_scratch` must
match the log-mass state's shape, dtype and device and be contiguous with
independent storage. The cached model uses this mode
and supplies persistent scratch. The cache has no bank-selection option.

**Failure contract:** callers must discard the cache after a failed decode,
including an asynchronous CUDA error. The recurrence overwrites the live state.
Local bounds masks protect cache writes, and debug mode reports invalid
positions and slots with device assertions. Old position, decay, and log-mass
scratch keep in-place updates race-free. Changing `DEBUG_MODE` requires a fresh
process or graph capture.

## Retained-attention launch policy

Retained-attention tile and query-split settings are internal launch choices.
Production does not read environment switches for packing or backward scheduling.
CUDA packing uses the fused producer; unsupported tensor contracts and explicit
shrinking retain the generic packing implementation. Tests cover the production
query-split boundary and compare fused packing with the eager reference.

## Model-level normalization reproducibility

The shared LayerNorm/RMSNorm backward uses deterministic shape-based row and
warp schedules. Timing-based selection changed FP32 reduction order and model
parameter gradients between fresh processes at B1/P256, even when logits and
loss were identical. Small feature vectors use 32 rows and four warps; the
row-wise kernel uses four warps through padded width 4096 and eight above it.
This schedule applies to all users of the shared normalization module, including
baseline models. It is separate from the recurrent backward's arithmetic.

## Backward common-mode constraint and shared FP32 precision

The matrix backward represents a log-query as `log_softmax(q) + logsumexp(q)`.
Its query-gradient reduction applies the corresponding Jacobian and the separate
log-mass cotangent: `dq -= softmax(q) * (sum(dq) - target)`. In exact arithmetic
this correction is zero when the independently accumulated terms agree. In
FP32 it redistributes their residual along the softmax weights. This is part of
the numerical representation, not an error detector: it would also remove a
common-mode implementation error. The independent FP64 gradient oracles remain
necessary; satisfying the gradient-sum constraint alone is not validation.

The shared `common/chunk_h.py` and `common/chunk_o.py` contractions explicitly
request TF32x3. This leaves BF16/FP16 tensor-core multiplication unchanged, but
also changes the precision and cost of FP32 callers outside Ark. Their FP32
recurrences use the more accurate exponential as well. This is a shared-module
policy change, not an Ark-only optimization; FP32 upstream performance should
not be inferred from the BF16 baseline measurements.
