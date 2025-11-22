"""
Base classes and interfaces for boundary-value eigenproblems
solved via shooting methods.
"""

from abc import ABC, abstractmethod


class BVPProblem(ABC):
    """
    General second-order eigenvalue problem cast as a 1st-order system:
        Y' = F(x, Y, λ),   Y = [y, y']
    with boundary conditions applied at x = a, b.

    Subclass this and implement:
        - rhs(self, x, Y, lam)
        - left_bc(self, lam)
        - residual(self, Y_right, lam)
    """

    def __init__(self, x_left, x_right, **data):
        self.x_left = x_left
        self.x_right = x_right
        # store arbitrary extra data (e.g. tabulated sources, coefficients)
        for key, value in data.items():
            setattr(self, key, value)

    @abstractmethod
    def rhs(self, x, Y, lam):
        """Return dY/dx given x, Y, and λ."""
        pass

    @abstractmethod
    def left_bc(self, lam):
        """
        Return initial conditions at x_left for given λ:
            Y(x_left; λ) = [y_left, yprime_left].
        Typically you fix a normalization here (e.g. y(a)=0, y'(a)=1).
        """
        pass

    @abstractmethod
    def residual(self, Y_right, lam):
        """
        Given Y(x_right; λ), return a scalar residual that should be zero
        when the boundary condition at x_right is satisfied.
        """
        pass
