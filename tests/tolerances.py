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

# Two programs on the same mesh from the same start, each converged to IPOPT's
# default 1e-8 on the scaled optimality error, differing only by a limit that is
# not reached. Measured 4e-12 on Linux. The cost is flat to about 1e-6 near the
# optimum of a mesh (a second solve of one program from its own answer moved
# that far), so 1e-5 covers another machine's arithmetic and stays ten times
# below what a different mesh moves.
SAME_MESH_COST_RTOL = 1e-5

# Two separately refined meshes for one problem. Refinement places thrust
# switches to a thousandth of the flight (switch_resolution), and the paths it
# takes differ between machines: 1.3e-4 was seen on the mass-carrying escape.
REFINED_MESH_COST_RTOL = 1e-3
