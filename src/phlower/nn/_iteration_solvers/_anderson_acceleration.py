from __future__ import annotations

from collections import deque

import torch
from phlower_tensor import PhlowerTensor
from phlower_tensor.collections import (
    IPhlowerTensorCollections,
    phlower_tensor_collection,
)

from phlower.nn._interface_iteration_solver import (
    IFIterationSolver,
    IOptimizeProblem,
)
from phlower.nn._iteration_solvers._fixed_point_adjoint import (
    attach_fixed_point_adjoint_gradient,
    create_fixed_point_adjoint_solver,
)
from phlower.nn._iteration_solvers._fixed_point_iteration_state import (
    IterationState,
    IterationStateChecker,
)
from phlower.settings._iteration_solver_setting import (
    AndersonAccelerationSolverSetting,
    IPhlowerIterationSolverSetting,
)
from phlower.utils import get_logger

_logger = get_logger(__name__)


def _flat(x: PhlowerTensor) -> torch.Tensor:
    return x.to_tensor().reshape(-1)


def _solve_coefficients(
    dG: torch.Tensor, g: torch.Tensor, regularization: float
) -> torch.Tensor:
    """Solve (dG^T dG + lambda D) theta = dG^T g with D = diag(dG^T dG).

    The system is solved on raw tensors (coefficients are dimensionless)
    so that the autograd graph is kept for unrolled differentiation.
    It is equilibrated by D^{-1/2}, i.e. solved as (C + lambda I) y = r
    with the correlation matrix C, so that
      - every column is regularized relative to its own scale, and the
        small differences near convergence are not suppressed;
      - the condition number is bounded by (m + lambda) / lambda even when
        dG is rank deficient (e.g. more differences than unknowns);
    Columns at round-off level (including exactly zero ones) get zero
    coefficients.

    Args:
        dG: (N, m) residual differences.
        g: (N,) right-hand side (-g_k for Anderson acceleration).
        regularization: relative ridge parameter lambda (> 0).

    Returns:
        torch.Tensor: (m,) coefficients theta.
    """
    gram = dG.transpose(0, 1) @ dG  # (m, m)
    rhs = dG.transpose(0, 1) @ g  # (m,)

    # Columns whose norm is at round-off level relative to the largest one
    # carry no information; give them zero coefficients. The double
    # `where` keeps both the forward and backward passes finite.
    d = torch.diagonal(gram)
    eps = torch.finfo(gram.dtype).eps
    is_valid = d > (eps * eps) * d.max().detach()
    d_safe = torch.where(is_valid, d, torch.ones_like(d))
    inv_sqrt_d = torch.where(is_valid, torch.rsqrt(d_safe), torch.zeros_like(d))
    corr = inv_sqrt_d[:, None] * gram * inv_sqrt_d[None, :]
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)

    y = torch.linalg.solve(corr + regularization * eye, inv_sqrt_d * rhs)
    return inv_sqrt_d * y


def _anderson_step(
    history: deque[tuple[PhlowerTensor, PhlowerTensor]],
    mixing: float,
    regularization: float,
) -> PhlowerTensor:
    """Compute the next iterate from (x_i, g_i) pairs (oldest first).

    g_i = f(x_i) - x_i is the fixed-point residual. With the differences
    from the latest point k,
    dX_j = x_{k-j} - x_k and dG_j = g_{k-j} - g_k (j = 1, ..., m),
    the coefficients theta solve dG theta = -g_k in the column-scaled
    ridge sense

        (dG^T dG + lambda D) theta = -dG^T g_k,  D = diag(dG^T dG),

    and the next iterate is

        x_{k+1} = x_k + beta g_k + sum_j theta_j (dX_j + beta dG_j).

    This is equivalent to choosing alpha with sum(alpha) = 1 minimizing
    || sum_i alpha_i g_i || and setting
    x_{k+1} = sum_i alpha_i (x_i + beta g_i).
    With no differences available (m = 0) this reduces to
    x_{k+1} = x_k + beta g_k.
    """
    x_k, g_k = history[-1]
    x_next = x_k + mixing * g_k

    pairs = list(history)
    n_diff = len(pairs) - 1
    if n_diff == 0:
        return x_next

    d_xs = [x_prev - x_k for x_prev, _ in pairs[:-1]]
    d_gs = [g_prev - g_k for _, g_prev in pairs[:-1]]

    theta = _solve_coefficients(
        torch.stack([_flat(d_g) for d_g in d_gs], dim=1),
        -_flat(g_k),
        regularization=regularization,
    )

    for j in range(n_diff):
        x_next = x_next + (d_xs[j] + mixing * d_gs[j]) * theta[j]
    return x_next


def _anderson_acceleration_core(
    problem: IOptimizeProblem,
    initial_values: IPhlowerTensorCollections,
    self: AndersonAccelerationSolver,
) -> IPhlowerTensorCollections:
    h_inputs = initial_values
    v = h_inputs.mask(self._keys)
    self._check_finite(v, stage="initial values", iteration=0)

    # memory_length differences need memory_length + 1 iterates.
    histories: dict[str, deque[tuple[PhlowerTensor, PhlowerTensor]]] = {
        k: deque(maxlen=self._memory_length + 1) for k in self._keys
    }

    for _ in range(self.max_iterations):
        R = problem.gradient(
            h_inputs,
            update_keys=self._keys,
            operator_keys=self._operator_keys,
        )

        iteration = self._iterated_state.n_iterated + 1
        self._check_finite(R, stage="residual", iteration=iteration)
        criteria = R.apply(torch.linalg.norm)
        self._check_finite(criteria, stage="residual norm", iteration=iteration)

        # Fixed-point map G(x) = x - R(x), so g = G(x) - x = -R(x).
        for k in self._keys:
            histories[k].append((v[k], -R[k]))

        self._iterated_state = self._iteration_checker.examine(
            criteria=criteria, current_state=self._iterated_state
        )

        _finished = self._iterated_state.is_finished(self.max_iterations)

        v_next = self._calculate_next(histories)

        if _finished:
            break

        self._check_finite(v_next, stage="updated values", iteration=iteration)

        h_inputs = h_inputs | v_next
        v = v_next

    if self._iterated_state.is_diverged:
        _diverged_msg = self._iterated_state.get_diverged_message(
            "Anderson acceleration", criteria
        )
        _logger.warning(_diverged_msg)

    if (
        self._iterated_state.is_diverged
        and self._exit_before_update_when_diverged
    ):
        _logger.info(
            "Exit before update."
            "Set exit_before_update_when_diverged as False "
            "to avoid this message."
        )
        return h_inputs.mask(self._keys)

    self._check_finite(
        v_next,
        stage="updated values",
        iteration=self._iterated_state.n_iterated,
    )
    h_inputs = h_inputs | v_next
    return h_inputs.mask(self._keys)


class AndersonAccelerationSolver(IFIterationSolver):
    """Anderson acceleration (type-II) for the fixed-point iteration
    x <- x - R(x), where R is the residual returned by
    ``IOptimizeProblem.gradient``.

    Each update key keeps its own history and mixing coefficients,
    as in ``BroydenSolver``.
    """

    @classmethod
    def from_setting(
        cls, setting: IPhlowerIterationSolverSetting
    ) -> AndersonAccelerationSolver:
        assert isinstance(setting, AndersonAccelerationSolverSetting)
        return AndersonAccelerationSolver(**setting.model_dump())

    def __init__(
        self,
        max_iterations: int,
        convergence_threshold: float,
        divergence_threshold: float,
        update_keys: list[str],
        memory_length: int = 10,
        mixing: float = 1.0,
        regularization: float = 1e-4,
        operator_keys: list[str] | None = None,
        exit_before_update_when_diverged: bool = False,
        exact_backward_flag: bool = True,
        adjoint_max_iterations: int = 100,
        adjoint_convergence_threshold: float = 1.0e-12,
        adjoint_divergence_threshold: float = 1.0e8,
        absolute_eval: bool = True,
    ) -> None:
        self._keys = update_keys
        self._memory_length = memory_length
        self._mixing = mixing
        self._regularization = regularization
        self._operator_keys = operator_keys
        self._exit_before_update_when_diverged = (
            exit_before_update_when_diverged
        )

        self._exact_backward_flag = exact_backward_flag

        self._iteration_checker = IterationStateChecker(
            max_iterations=max_iterations,
            convergence_threshold=convergence_threshold,
            divergence_threshold=divergence_threshold,
        )
        self._iterated_state = IterationState(
            n_iterated=0,
            is_converged=False,
            is_diverged=False,
        )

        # The adjoint solver is only used when the iteration graph is not kept.
        self._fixed_point_adjoint_solver = (
            None
            if exact_backward_flag
            else create_fixed_point_adjoint_solver(
                max_iterations=adjoint_max_iterations,
                convergence_threshold=adjoint_convergence_threshold,
                divergence_threshold=adjoint_divergence_threshold,
            )
        )

        self._absolute_eval = absolute_eval

    @property
    def max_iterations(self) -> int:
        return self._iteration_checker._max_iterations

    @property
    def convergence_threshold(self) -> float:
        return self._iteration_checker._convergence_threshold

    @property
    def divergence_threshold(self) -> float:
        return self._iteration_checker._divergence_threshold

    def zero_residuals(self) -> None:
        self._iterated_state = IterationState(
            n_iterated=0, is_converged=False, is_diverged=False
        )

    def get_n_iterated(self) -> int:
        return self._iterated_state.n_iterated

    def get_converged(self) -> bool:
        return self._iterated_state.is_converged

    def _check_finite(
        self,
        values: IPhlowerTensorCollections,
        *,
        stage: str,
        iteration: int,
    ) -> None:
        for key in values.keys():
            if not torch.isfinite(values[key].to_tensor()).all():
                self._iterated_state = IterationState(
                    n_iterated=iteration,
                    is_converged=False,
                    is_diverged=True,
                )
                raise FloatingPointError(
                    "Anderson acceleration solver encountered NaN or Inf in "
                    f"{stage} for key {key!r} at iteration {iteration}."
                )

    def _calculate_next(
        self,
        histories: dict[str, deque[tuple[PhlowerTensor, PhlowerTensor]]],
    ) -> IPhlowerTensorCollections:
        return phlower_tensor_collection(
            {
                k: _anderson_step(
                    histories[k],
                    mixing=self._mixing,
                    regularization=self._regularization,
                )
                for k in self._keys
            }
        )

    def run(
        self,
        initial_values: IPhlowerTensorCollections,
        problem: IOptimizeProblem,
    ) -> IPhlowerTensorCollections:
        """Run the iteration, raising FloatingPointError for nonfinite values.

        Checks cover the updated variables, residuals and their norms, and
        updates actually adopted, including the returned final update.

        With exact_backward_flag, gradients are backpropagated through all
        iterations. Otherwise, the iteration runs without a graph and the
        gradient at the returned values is given by the adjoint method.
        """

        if self._exact_backward_flag:
            return _anderson_acceleration_core(problem, initial_values, self)

        with torch.no_grad():
            x_star = _anderson_acceleration_core(problem, initial_values, self)
        x_star = x_star.apply(lambda v: v.detach())

        if not torch.is_grad_enabled():
            return x_star

        if not self._iterated_state.is_converged:
            _logger.warning(
                "Anderson Acceleration solver did not converge. "
                "The adjoint gradient assumes a vanishing residual "
                "and may be inaccurate."
            )

        return attach_fixed_point_adjoint_gradient(
            problem,
            initial_values,
            x_star,
            keys=self._keys,
            operator_keys=self._operator_keys,
            fixed_point_adjoint_solver=self._fixed_point_adjoint_solver,
            solver_name="AndersonAcceleration",
            absolute_eval=self._absolute_eval,
        )
