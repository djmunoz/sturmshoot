"""
Generic shooting-based eigenvalue solver for 2nd-order BVPs.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root_scalar


class ShootingEigenSolver:
    """
    Shooting-based eigenvalue solver operating on a BVPProblem instance.

    Usage:
        solver = ShootingEigenSolver(problem)
        lam, x, y = solver.eigenpair(lam_left, lam_right)
    """

    def __init__(self, problem, integrator=solve_ivp):
        self.problem = problem
        self.integrator = integrator

    def shoot(self, lam, n_points=1000, rtol=1e-8, atol=1e-10):
        """
        Integrate for a given λ and return x, Y, and the residual.

        Parameters
        ----------
        lam : float
            Eigenvalue guess.
        n_points : int
            Number of points at which to sample the solution.
        rtol, atol : float
            Tolerances passed to the ODE integrator.

        Returns
        -------
        x : ndarray
            Grid points from x_left to x_right.
        Y : ndarray, shape (2, n_points)
            Solution array [y(x), y'(x)].
        res : float
            Residual enforcing the right boundary condition.
        """
        p = self.problem
        x_span = (p.x_left, p.x_right)
        Y0 = p.left_bc(lam)

        sol = self.integrator(
            fun=lambda x, Y: p.rhs(x, Y, lam),
            t_span=x_span,
            y0=np.array(Y0, dtype=float),
            t_eval=np.linspace(p.x_left, p.x_right, n_points),
            rtol=rtol,
            atol=atol,
        )

        if not sol.success:
            raise RuntimeError(f"Integration failed for λ={lam}: {sol.message}")

        Y_right = sol.y[:, -1]
        res = p.residual(Y_right, lam)
        return sol.t, sol.y, res

    def residual(self, lam):
        """
        Convenience wrapper for root-finders: R(λ) = residual at right BC.
        """
        _, _, res = self.shoot(lam)
        return res

    def find_eigenvalue(self, lam_left, lam_right, **brent_kwargs):
        """
        Find one eigenvalue in [lam_left, lam_right] by solving residual(λ)=0.

        Parameters
        ----------
        lam_left, lam_right : float
            Bracketing interval for the eigenvalue.
        brent_kwargs :
            Extra keyword arguments to scipy.optimize.brentq.

        Returns
        -------
        lam : float
            Eigenvalue.
        """
        root = brentq(self.residual, lam_left, lam_right, **brent_kwargs)
        return root

    def eigenpair(
        self,
        lam_left,
        lam_right,
        n_points=1000,
        normalize=True,
        **brent_kwargs,
    ):
        """
        Find eigenvalue in [lam_left, lam_right] and return (λ, x, y(x)).

        Parameters
        ----------
        lam_left, lam_right : float
            Bracketing interval.
        n_points : int
            Number of points for the final integration.
        normalize : bool
            If True, L2-normalize y(x) on [x_left, x_right].
        brent_kwargs :
            Extra keyword arguments to scipy.optimize.brentq.

        Returns
        -------
        lam : float
            Eigenvalue.
        x : ndarray
            Grid.
        y : ndarray
            Eigenfunction sampled on x.
        """
        lam = self.find_eigenvalue(lam_left, lam_right, **brent_kwargs)
        x, Y, _ = self.shoot(lam, n_points=n_points)
        y = Y[0]

        if normalize:
            norm = np.sqrt(np.trapz(y**2, x))
            if norm != 0:
                y = y / norm

        return lam, x, y

    def eigenpair_from_guess(
        self,
        lam_guess,
        rel_bracket=0.2,
        max_expand=6,
        use_secant=False,
        n_points=1000,
        normalize=True,
        **root_kwargs,
    ):
        """
        Find an eigenpair starting from a single eigenvalue guess.

        By default, tries to build a bracket [λ(1-δ), λ(1+δ)] around lam_guess
        and use brentq. Optionally, use a secant method with no strict bracketing.
        """
        if use_secant:
            def f(lam):
                return self.residual(lam)

            result = root_scalar(
                f,
                x0=lam_guess * (1 - rel_bracket),
                x1=lam_guess * (1 + rel_bracket),
                method="secant",
                **root_kwargs,
            )
            if not result.converged:
                raise RuntimeError(f"Secant root finder failed near λ={lam_guess}")
            lam = result.root
            x, Y, _ = self.shoot(lam, n_points=n_points)
            y = Y[0]
        else:
            left = lam_guess * (1.0 - rel_bracket)
            right = lam_guess * (1.0 + rel_bracket)

            f_left = self.residual(left)
            f_right = self.residual(right)

            for _ in range(max_expand):
                if np.sign(f_left) * np.sign(f_right) < 0:
                    lam = self.find_eigenvalue(left, right, **root_kwargs)
                    x, Y, _ = self.shoot(lam, n_points=n_points)
                    y = Y[0]
                    break

                left *= (1.0 - rel_bracket)
                right *= (1.0 + rel_bracket)
                f_left = self.residual(left)
                f_right = self.residual(right)
            else:
                raise RuntimeError(
                    f"Could not bracket a root near λ={lam_guess} "
                    f"after {max_expand} expansions."
                )

        if normalize:
            norm = np.sqrt(np.trapz(y**2, x))
            if norm != 0:
                y = y / norm

        return lam, x, y

    def eigenpairs_from_guesser(
        self,
        guesser,
        n_modes,
        start_index=0,
        **kwargs,
    ):
        """
        Compute several eigenpairs using an eigenvalue guesser.

        Parameters
        ----------
        guesser : callable
            Anything that implements guesser(n) -> λ_guess.
        n_modes : int
            Number of modes to compute.
        start_index : int
            Starting mode index (e.g. 0 or 1).
        kwargs :
            Passed through to eigenpair_from_guess.

        Returns
        -------
        modes : list of (lam, x, y)
        """
        modes = []
        for k in range(n_modes):
            n = start_index + k
            lam_guess = guesser(n)
            lam, x, y = self.eigenpair_from_guess(lam_guess, **kwargs)
            modes.append((lam, x, y))
        return modes
