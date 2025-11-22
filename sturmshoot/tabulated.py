import numpy as np
from scipy.interpolate import interp1d


class TabulatedFunction:
    """
    Simple wrapper over a tabulated scalar function f(x) defined on x_grid.

    By default we use a smooth interpolant (cubic) so ODE solvers see a
    reasonably smooth function.

    Parameters
    ----------
    x_grid : array_like
        Grid points where the function is tabulated.
    values : array_like
        Function values f(x_grid).
    kind : str
        Interpolation kind passed to scipy.interpolate.interp1d.
        "cubic" is usually a good default.
    fill_value : str or (float, float)
        How to handle out-of-bounds x. "extrapolate" or a pair of
        endpoint values.
    """

    def __init__(self, x_grid, values, kind="cubic", fill_value="extrapolate"):
        x_grid = np.asarray(x_grid)
        values = np.asarray(values)

        if x_grid.ndim != 1:
            raise ValueError("x_grid must be 1D.")
        if values.shape[0] != x_grid.shape[0]:
            raise ValueError("values must match x_grid length.")

        self._interp = interp1d(
            x_grid,
            values,
            kind=kind,
            bounds_error=False,
            fill_value=fill_value,
            assume_sorted=False,
        )

    def __call__(self, x):
        return self._interp(x)
