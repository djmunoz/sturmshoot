import numpy as np

from ..problem import BVPProblem


class SimpleDirichletSL(BVPProblem):
    r"""
    Canonical homogeneous Sturm–Liouville problem:

        y''(x) + λ y(x) = 0,   x ∈ (0, π)
        y(0) = 0,  y(π) = 0.

    Exact spectrum:
        λ_n = n^2,  y_n(x) = sin(n x),  n = 1, 2, 3, ...

    This is useful as a regression test and a simple example of how
    to implement a homogeneous SL operator in the shooting framework.
    """

    def __init__(self, x_left: float = 0.0, x_right: float = np.pi):
        super().__init__(x_left, x_right)

    def rhs(self, x, Y, lam):
        """
        First-order system:
            y' = v
            v' = -λ y
        """
        y, v = Y
        dy_dx = v
        dv_dx = -lam * y
        return np.array([dy_dx, dv_dx])

    def left_bc(self, lam):
        """
        Enforce y(0) = 0 and choose y'(0) = 1 as normalization.
        """
        y0 = 0.0
        v0 = 1.0
        return [y0, v0]

    def residual(self, Y_right, lam):
        """
        Right BC y(π) = 0 → residual = y(π).
        """
        y_right, v_right = Y_right
        return y_right
