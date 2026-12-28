"""Jacobian-free Newton-Krylov (JFNK) solver.

Solves R(x) = 0 for the update keys by Newton's method,

    J(x_k) dx_k = R(x_k),    x_{k+1} = x_k - dx_k,

where J = dR/dx. The linear system is solved by BiCGStab, and J is never
formed: J v is approximated by a forward difference of the residual,

    J v ~ (R(x + eps v) - R(x)) / eps,
    eps = sqrt(machine epsilon) * (1 + ||x|| + ||R(x)||) / ||v||.

The relative error of J v is at least about sqrt(machine epsilon), i.e.
3.5e-4 in float32, which limits the accuracy of each Newton step. Under
autocast, the residual is only as accurate as the autocast dtype, so its
machine epsilon is used instead (sqrt(eps) = 8.8e-2 in bfloat16).

All update keys are packed into a single vector so that the Newton step
covers the coupled system.
"""

from __future__ import annotations

import dataclasses as dc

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
from phlower.nn._iteration_solvers._bicgstab_solver import (
    BiCGStabSolver,
    _bicgstab_core,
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
    IPhlowerIterationSolverSetting,
    NewtonSolverSetting,
)
from phlower.utils import get_logger

_logger = get_logger(__name__)


@dc.dataclass(frozen=True, init=False)
class _NewtonFixedParameters:
    # All update keys are packed into this single key for the linear solve.
    _NEWTON_KEY: str = "_newton"

    _SOLVER_NAME: str = "Newton"


def _fd_relative_step(dtype: torch.dtype) -> float:
    """sqrt(machine epsilon), the usual relative step of forward differences.

    About 3.5e-4 for float32 and 1.5e-8 for float64.
    """
    return float(torch.finfo(dtype).eps) ** 0.5


class _Packer:
    """Convert between the update keys and one flat torch.Tensor."""

    def __init__(
        self, keys: list[str], reference: IPhlowerTensorCollections
    ) -> None:
        self._keys = keys
        self._shapes = [reference[k].to_tensor().shape for k in keys]
        self._sizes = [reference[k].to_tensor().numel() for k in keys]

    def pack(self, values: IPhlowerTensorCollections) -> torch.Tensor:
        return torch.cat(
            [values[k].to_tensor().reshape(-1) for k in self._keys]
        )

    def unpack(self, packed: torch.Tensor) -> list[torch.Tensor]:
        return [
            t.reshape(shape)
            for t, shape in zip(
                packed.split(self._sizes), self._shapes, strict=True
            )
        ]


def _like(tensor: torch.Tensor, reference: PhlowerTensor) -> PhlowerTensor:
    """Wrap tensor as a PhlowerTensor with the attributes of reference."""
    return PhlowerTensor(
        tensor,
        dimension_tensor=reference.dimension,
        is_time_series=reference.is_time_series,
        is_voxel=reference.is_voxel,
    )


def _newton_step(
    problem: IOptimizeProblem,
    h_inputs: IPhlowerTensorCollections,
    R: IPhlowerTensorCollections,
    self: NewtonSolver,
) -> IPhlowerTensorCollections:
    """Return x - dx with J dx = R, solved by BiCGStab with finite-difference
    Jacobian-vector products."""
    keys = self._keys
    key = _NewtonFixedParameters._NEWTON_KEY
    packer = _Packer(keys, h_inputs)

    x_packed = packer.pack(h_inputs)
    R_packed = packer.pack(R)
    rhs_norm = torch.linalg.norm(R_packed)
    # Scale of the finite-difference step. ||R|| is included because the
    # difference R(x + eps v) - R(x) is lost in the rounding of R when
    # ||R|| is much larger than ||x|| (e.g. starting from x = 0). Near the
    # solution R vanishes and the step becomes relative to x.
    # R has the dimension of x (R = u - u(t) - D[u] dt), so they can be added.
    step_scale = 1.0 + torch.linalg.norm(x_packed) + rhs_norm
    # Under autocast, matrix products in R are rounded to the autocast dtype
    # whatever the dtype of x is, so the dtype of x does not tell the accuracy
    # of R. A step smaller than that rounding would be lost in it.
    device_type = x_packed.device.type
    rel_step = _fd_relative_step(
        torch.get_autocast_dtype(device_type)
        if torch.is_autocast_enabled(device_type)
        else x_packed.dtype
    )

    def jacobian_matvec(
        v: IPhlowerTensorCollections,
        update_keys: list[str],
        operator_keys: list[str] | None = None,
    ) -> IPhlowerTensorCollections:
        v_packed = v[key].to_tensor()
        v_norm = torch.linalg.norm(v_packed)
        if v_norm == 0:
            return phlower_tensor_collection({key: torch.zeros_like(v_packed)})

        eps = rel_step * step_scale / v_norm
        x_pert = phlower_tensor_collection(
            {
                k: _like(h_inputs[k].to_tensor() + eps * dv, h_inputs[k])
                for k, dv in zip(keys, packer.unpack(v_packed), strict=True)
            }
        )
        R_pert = problem.gradient(
            h_inputs | x_pert,
            update_keys=keys,
            operator_keys=self._operator_keys,
        )
        return phlower_tensor_collection(
            {key: (packer.pack(R_pert) - R_packed) / eps}
        )

    # Solve for the unit-norm right-hand side so that the thresholds of the
    # linear solver are relative to ||R||; the solution is scaled back below.
    if rhs_norm == 0:
        return h_inputs.mask(keys)

    b = phlower_tensor_collection({key: R_packed / rhs_norm})
    w0 = phlower_tensor_collection({key: torch.zeros_like(R_packed)})

    self._linear_solver.zero_residuals()
    (w,) = _bicgstab_core(jacobian_matvec, b, w0, self._linear_solver)

    if self._linear_solver.get_diverged():
        _logger.warning(
            "Newton solver: the linear solve diverged or broke down. "
            "The Jacobian may be singular or ill-conditioned."
        )
    elif not self._linear_solver.get_converged():
        _logger.debug(
            "Newton solver: the linear solve did not converge in "
            f"{self._linear_solver._max_iterations} iterations. "
            "The approximate step is used."
        )

    dx = packer.unpack(w * rhs_norm)
    return phlower_tensor_collection(
        {
            k: _like(h_inputs[k].to_tensor() - d, h_inputs[k])
            for k, d in zip(keys, dx, strict=True)
        }
    )


def _newton_core(
    problem: IOptimizeProblem,
    initial_values: IPhlowerTensorCollections,
    self: NewtonSolver,
) -> IPhlowerTensorCollections:
    h_inputs = initial_values
    self._check_finite(
        h_inputs.mask(self._keys), stage="initial values", iteration=0
    )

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

        self._iterated_state = self._iteration_checker.examine(
            criteria=criteria, current_state=self._iterated_state
        )
        _finished = self._iterated_state.is_finished(self.max_iterations)

        v_next = _newton_step(problem, h_inputs, R, self)

        if _finished:
            break

        self._check_finite(v_next, stage="updated values", iteration=iteration)
        h_inputs = h_inputs | v_next

    if self._iterated_state.is_diverged:
        _diverged_msg = self._iterated_state.get_diverged_message(
            _NewtonFixedParameters._SOLVER_NAME, criteria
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


class NewtonSolver(IFIterationSolver):
    @classmethod
    def from_setting(
        cls, setting: IPhlowerIterationSolverSetting
    ) -> NewtonSolver:
        assert isinstance(setting, NewtonSolverSetting)
        return NewtonSolver(**setting.model_dump())

    def __init__(
        self,
        max_iterations: int,
        convergence_threshold: float,
        divergence_threshold: float,
        update_keys: list[str],
        operator_keys: list[str] | None = None,
        exit_before_update_when_diverged: bool = False,
        linear_max_iterations: int = 100,
        linear_convergence_threshold: float = 1.0e-8,
        linear_divergence_threshold: float = 1.0e8,
        exact_backward_flag: bool = True,
        adjoint_max_iterations: int = 100,
        adjoint_convergence_threshold: float = 1.0e-12,
        adjoint_divergence_threshold: float = 1.0e8,
        absolute_eval: bool = True,
    ) -> None:
        """
        Args:
            linear_*: BiCGStab for the Newton step J dx = R. The thresholds
                apply to the squared residual norm relative to ||R||^2,
                e.g. 1e-8 means ||J dx - R|| < 1e-4 ||R||.
            exact_backward_flag: If True, gradients are backpropagated
                through all Newton and BiCGStab iterations, which is costly.
                If False, the adjoint method is used at the returned values.
            adjoint_*, absolute_eval: BiCGStab for the adjoint system.
                See create_fixed_point_adjoint_solver.
        """
        self._keys = update_keys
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

        self._linear_solver = BiCGStabSolver(
            max_iterations=linear_max_iterations,
            convergence_threshold=linear_convergence_threshold,
            divergence_threshold=linear_divergence_threshold,
            update_keys=[_NewtonFixedParameters._NEWTON_KEY],
            dict_variable_to_right={},
            dict_variable_to_dirichlet={},
            # Non-convergence is reported by _newton_step instead.
            log_level="debug",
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
                    f"Newton solver encountered NaN or Inf in {stage} "
                    f"for key {key!r} at iteration {iteration}."
                )

    def run(
        self,
        initial_values: IPhlowerTensorCollections,
        problem: IOptimizeProblem,
    ) -> IPhlowerTensorCollections:
        """Run the iteration, raising FloatingPointError for nonfinite values.

        With exact_backward_flag, gradients are backpropagated through all
        iterations. Otherwise, the iteration runs without a graph and the
        gradient at the returned values is given by the adjoint method.
        """
        if self._exact_backward_flag:
            return _newton_core(problem, initial_values, self)

        with torch.no_grad():
            x_star = _newton_core(problem, initial_values, self)
        x_star = x_star.apply(lambda v: v.detach())

        if not torch.is_grad_enabled():
            return x_star

        return attach_fixed_point_adjoint_gradient(
            problem,
            initial_values,
            x_star,
            keys=self._keys,
            operator_keys=self._operator_keys,
            fixed_point_adjoint_solver=self._fixed_point_adjoint_solver,
            solver_name=_NewtonFixedParameters._SOLVER_NAME,
            absolute_eval=self._absolute_eval,
        )
