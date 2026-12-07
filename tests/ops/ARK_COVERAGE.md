# ARK behavioral test coverage

The selected `--precision` names an accuracy criterion, not a model dtype or a
promise that every implementation supports every numerical domain.

The log-state suites cover ordinary positive features, extreme log coordinates, chunk boundaries, decay resets, disjoint extrema, and long contexts. They check outputs, gradients, recurrent state, and generation cache recovery.

`test_logstate_prefill_contract.py` uses an independent token-by-token FP64 oracle. For ordinary cases, it takes the FP32 logarithm of the supplied BF16 feature values. Extreme cases use FP32 log inputs and BF16 values. baseline-budget comparisons use a low-precision eager baseline on those same inputs. fixed-budget comparisons use normalized RMS. Recurrent mean and log mass use the policy's state and log criteria.

The same file retains stream consistency checks across the established shapes
and structural-zero cases. Those checks retain fixed agreement tolerances.
The analytic scalar dtype regression is likewise a fixed dtype contract.

`test_log_feature_reference.py` consolidates the formerly duplicated oracle
and reference suites, preserving unique cases and stronger state assertions.
baseline-budget and fixed-budget use the same FA-style FP32 LSE tolerance for log mass:
`atol=rtol=1e-5`, applied to logarithms directly, with exact absence masks.
This project contract adopts FA's combine-test tolerance; it is not a claim
that upstream FA uses it for every attention operation. Outputs and gradients
continue to use their distinct selected-policy criteria. Serial-kernel and checkpoint-schedule
tests were removed with the implementation; they no longer describe production.

`test_logstate_prefill_contract.py` checks hard rejection of unsupported
values/devices even outside DEBUG_MODE, FP64 log-coordinate rejection before
conversion, and compiled/eager matrix forward/backward parity. Its oracle cases
retain MHA, GQA ratios 2/3/7/8/9, D=127/128/129, V=63/64/65 and partial D=31/V=96
coverage at T=70, now through the production matrix implementation without
patching algorithm dispatch. `test_ark_matrix_training.py` covers the matrix
forward, final state and six gradients against the independent FP64 oracle,
including resets, absent mass, extreme logs and partial chunks. These are
BF16-value SM90 contracts; FP16/FP32 values are no longer supported by log-state
prefill. Shared summary tests may still exercise its internal FP32 arithmetic.

`test_packed_attention_bounds.py` exercises contiguous query/output address ranges
above 2**31 elements and a small logical tensor with a >2**31 batch stride.
Forward, log-normalizer, dQ, dK, dV and decay gradients are compared with
batch-sliced execution. Invalid-value rejection tests enable DEBUG_MODE=1;
ordinary tests retain DEBUG_MODE=0.

`test_aux_integration.py` compares full-input and router-only backward
with identical inputs, including duplicate sampled positions, GQA and both
raw-feature/log-feature and score/logit router interfaces.
