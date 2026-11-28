"""Shared test tolerances.

Every numerical test names the tolerance it uses and why, so a loosened check is
visible in review.
"""

import numpy as np

EPS = float(np.finfo(np.float64).eps)

# A multiply then divide by the same factor, or a rotation and its inverse, loses
# a few ulps at most.
ROUNDTRIP_RTOL = 8 * EPS

# Values quoted in the thesis with 5 significant figures.
THESIS_5SIG_RTOL = 1e-4

# Values quoted in thesis Appendix A with 7 significant figures.
THESIS_7SIG_RTOL = 1e-6

# Thesis Table 3.1's scaled halo state matches Appendix A to about 4 digits only
# (worst case: vy0, 2.1e-4 relative).
THESIS_TABLE31_RTOL = 5e-4
