import numpy as np

from ..problem import BVPProblem
from ..tabulated import TabulatedFunction


class InhomogeneousSineProblem(BVPProblem):
    r"""
    Toy problem:
        y''(x) + λ y(x) = sin(x),   x ∈ (0, π)
        y(0) = 0,  y(π) = 0.

    The sin(x) term is represented via a tabulated function + interpolation.
    """

    def __init__(self, n_tab=1001):
        x_left = 0.0
        x_right = np.pi

        # Build a fine tabulation of s(x) = sin(x)
        x_grid = np.linspace(x_left, x_right, n_tab)
        s_vals = np.sin(x_grid)

        source = TabulatedFunction(x_grid, s_vals, kind="cubic")
        super().__init__(x_left, x_right, source=source)

    def rhs(self, x, Y, lam):
        y, v = Y
        s = self.source(x)  # interpolated sin(x)

        dy_dx = v
        # v' = -λ y + s(x)
        dv_dx = -lam * y + s

        return np.array([dy_dx, dv_dx])

    def left_bc(self, lam):
        # y(0) = 0, choose y'(0) = 0 as a simple normalization here
        return [0.0, 0.0]

    def residual(self, Y_right, lam):
        # Right boundary: y(π) = 0 → residual = y(π)
        y_right, _ = Y_right
        return y_right
