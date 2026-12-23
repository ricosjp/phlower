"""Iteration state shared by nonlinear fixed-point solvers.

Used by the Barzilai-Borwein, Broyden, Anderson acceleration and Newton
solvers, which judge convergence and divergence from a residual norm. The
linear solvers (CG, BiCGStab) keep their own convergence flags.
"""

from __future__ import annotations

from typing import NamedTuple

from phlower_tensor.collections import IPhlowerTensorCollections


class IterationState(NamedTuple):
    """Iteration status."""

    n_iterated: int
    is_converged: bool
    is_diverged: bool

    def is_finished(self, max_iterations: int) -> bool:
        if self.is_converged or self.is_diverged:
            return True
        if self.n_iterated >= max_iterations:
            return True
        return False

    def get_diverged_message(self, solver_name: str, criteria: float) -> str:
        return (
            f"{solver_name} solver has diverged at iteration "
            f"{self.n_iterated}. with criteria value {criteria}. "
        )


class IterationStateChecker:
    """Update an IterationState from the residual norm of each iteration."""

    def __init__(
        self,
        max_iterations: int,
        convergence_threshold: float,
        divergence_threshold: float,
    ) -> None:
        self._max_iterations = max_iterations
        self._convergence_threshold = convergence_threshold
        self._divergence_threshold = divergence_threshold

    def examine(
        self,
        criteria: IPhlowerTensorCollections,
        current_state: IterationState,
    ) -> IterationState:
        n_iterated = current_state.n_iterated + 1
        is_diverged = criteria > self._divergence_threshold
        is_converged = criteria < self._convergence_threshold

        return IterationState(
            n_iterated=n_iterated,
            is_converged=is_converged,
            is_diverged=is_diverged,
        )
