"""Numerical bounds for skipping negligible packed attention tiles."""

import triton.language as tl

# Limit the magnitudes used in the FP32 decay differences and norm bounds.
MAX_ABS_LOG_SCORE = tl.constexpr(2.0 ** 20)
MAX_ABS_COMPONENT = tl.constexpr(64.0)
# Backward also bounds the log-mass gradient and softmax correction.
MAX_ABS_COTANGENT = tl.constexpr(2.0 ** 24)

# Forward compares two scores against an anchor. Backward bounds a single
# score. Both include rounding headroom in the dot-product bound.
FORWARD_SPREAD_FACTOR = tl.constexpr(2.02)
BACKWARD_SCORE_FACTOR = tl.constexpr(1.02)
# Require this log gap before treating a tile as negligible in backward.
BACKWARD_LOG_GAP = tl.constexpr(96.0)
