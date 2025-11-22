# sturmshoot

A tiny Python library for solving eigenvalue boundary value problems (Sturm–Liouville–like) using **shooting methods**.

The core idea:

- You define your problem as a first–order system
  \[
    Y' = F(x, Y, \lambda), \quad Y = [y, y'] ,
  \]
  plus boundary conditions at the left and right endpoints.
- `sturmshoot` handles the ODE integration and wraps it in a root–finder
  to obtain eigenvalues and eigenfunctions.

This is meant to be **simple, readable, and easy to hack** for custom problems.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/sturmshoot.git
cd sturmshoot
```

Install in editable/development mode:

```bash
pip install -e .
```

Requirements (installed automatically if using `pip`):

- `numpy`
- `scipy`
- `matplotlib` (only needed for plotting in examples)

---

## Basic usage

### 1. Define your eigenproblem

Subclass `BVPProblem` and implement:

- `rhs(self, x, Y, lam)` – the right–hand side of the 1st–order system  
- `left_bc(self, lam)` – initial conditions at the left boundary  
- `residual(self, Y_right, lam)` – scalar residual enforcing the right BC

Example: textbook problem
\[
  y'' + \lambda y = 0, \quad x \in (0,\pi), \quad y(0)=0,\quad y(\pi)=0.
\]

```python
import numpy as np
from sturmshoot import BVPProblem, ShootingEigenSolver


class SimpleDirichletSL(BVPProblem):
    def __init__(self):
        super().__init__(0.0, np.pi)

    def rhs(self, x, Y, lam):
        # Y = [y, v], v = y'
        y, v = Y
        return np.array([v, -lam * y])

    def left_bc(self, lam):
        # y(0) = 0, choose y'(0) = 1 (arbitrary normalization)
        return [0.0, 1.0]

    def residual(self, Y_right, lam):
        # Right boundary: y(π) = 0
        y_right, _ = Y_right
        return y_right
```

### 2. Solve for an eigenpair

```python
problem = SimpleDirichletSL()
solver = ShootingEigenSolver(problem)

# Find first eigenvalue λ in a bracket [0.1, 5.0]
lam1, x, y = solver.eigenpair(lam_left=0.1, lam_right=5.0)

print("First eigenvalue:", lam1)
```

`eigenpair` also returns the eigenfunction `y(x)` (L²–normalized by default).

---

## Examples

Example scripts live in `examples/`:

- `examples/simple_dirichlet_sl.py` – canonical homogeneous SL problem  
- `examples/inhomogeneous_sine_example.py` – toy inhomogeneous problem with a tabulated source

Run them from the repo root, e.g.:

```bash
python examples/simple_dirichlet_sl.py
```

---

## API overview

### `BVPProblem`

Base class you subclass to describe a problem.

```python
class BVPProblem:
    def __init__(self, x_left, x_right, **data):
        self.x_left = x_left
        self.x_right = x_right
        for key, value in data.items():
            setattr(self, key, value)

    def rhs(self, x, Y, lam): ...
    def left_bc(self, lam): ...
    def residual(self, Y_right, lam): ...
```

### `ShootingEigenSolver`

Numerical engine for shooting + root–finding.

Key methods:

- `shoot(lam, n_points=1000, rtol=1e-8, atol=1e-10)`
- `find_eigenvalue(lam_left, lam_right, **brent_kwargs)`
- `eigenpair(lam_left, lam_right, n_points=1000, normalize=True, **brent_kwargs)`
- `eigenpair_from_guess(lam_guess, rel_bracket=0.2, ...)`
- `eigenpairs_from_guesser(guesser, n_modes, ...)`

### `TabulatedFunction`

Helper for tabulated inhomogeneous/source terms, using smooth interpolation.

---

## Development

Run tests:

```bash
pytest
```

(Or `python -m pytest` if you prefer.)

Contributions / suggestions are welcome. The goal is to keep this
library small and transparent, mainly as a teaching and prototyping tool
for Sturm–Liouville–type eigenvalue problems.
