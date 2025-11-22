from typing import Protocol


class EigenvalueGuesser(Protocol):
    """
    Simple protocol for eigenvalue guessers.

    Any object that implements:
        __call__(self, n: int) -> float
    can be used to generate eigenvalue guesses for mode index n.
    """

    def __call__(self, n: int) -> float:  # pragma: no cover - protocol signature
        ...
