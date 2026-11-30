"""Shared test tolerances.

Every numerical test names the tolerance it uses and why, so a loosened check is
visible in review.
"""

import numpy as np

EPS = float(np.finfo(np.float64).eps)

# A multiply then divide by the same factor, or a rotation and its inverse, loses
# a few ulps at most.
ROUNDTRIP_RTOL = 8 * EPS

# Values quoted in the reference with 5 significant figures.
REFERENCE_5SIG_RTOL = 1e-4

# Values quoted in the reference with 7 significant figures.
REFERENCE_7SIG_RTOL = 1e-6

# The reference's scaled halo state matches its unscaled one to about 4 digits only
# (worst case: vy0, 2.1e-4 relative).
REFERENCE_STATE_RTOL = 5e-4
