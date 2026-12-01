"""Adjoint gradient for nonlinear fixed-point solvers (BB, Broyden).

At a converged point x* with R(x*; theta) = 0, the gradient of a loss L
with respect to theta is

    dL/dtheta = -w^T dR/dtheta,    (dR/dx)^T w = dL/dx*,

so the iteration graph does not have to be kept.

This differs from the adjoint of the linear solvers (CG, BiCGStab), which
solves A^T w = dL/dx for a fixed matrix A. Here the Jacobian dR/dx is
only available through vector-Jacobian products of the residual.
"""

from __future__ import annotations

import dataclasses as dc

import torch
from phlower_tensor import PhlowerTensor
from phlower_tensor.collections import (
    IPhlowerTensorCollections,
    phlower_tensor_collection,
)

from phlower.nn._interface_iteration_solver import IOptimizeProblem
from phlower.nn._iteration_solvers._bicgstab_solver import (
    BiCGStabSolver,
    _bicgstab_core,
)
from phlower.utils import get_logger

_logger = get_logger(__name__)


@dc.dataclass(frozen=True, init=False)
class _FixedPointAdjointParameters:
    # All update keys are packed into this single key for the adjoint solve,
    # so that the Krylov inner products cover the coupled system.
    _FIXED_POINT_ADJOINT_KEY: str = "_fixed_point_adjoint"


def create_fixed_point_adjoint_solver(
    max_iterations: int,
    convergence_threshold: float,
    divergence_threshold: float,
) -> BiCGStabSolver:
    """BiCGStab for the adjoint system.

    The thresholds apply to the squared residual norm of the adjoint system.
    With absolute_eval (the default), they are absolute values. Otherwise,
    the right-hand side dL/dx* is normalized to unit norm before the solve,
    so they are relative to ||dL/dx*||^2.
    """
    return BiCGStabSolver(
        max_iterations=max_iterations,
        convergence_threshold=convergence_threshold,
        divergence_threshold=divergence_threshold,
        update_keys=[_FixedPointAdjointParameters._FIXED_POINT_ADJOINT_KEY],
        dict_variable_to_right={},
        dict_variable_to_dirichlet={},
        # Non-convergence is reported by _check_adjoint_solution instead.
        log_level="debug",
    )


@dc.dataclass(frozen=True)
class _FixedPointAdjointContext:
    """What the backward pass needs to solve the adjoint system.

    Attributes:
        residuals: R(x*) of the update keys, evaluated once in
            attach_fixed_point_adjoint_gradient. Their graph is reused for
            the vector-Jacobian products (dR/dx)^T v.
        x_leaves: Leaf tensors of x* that R was evaluated at.
        linear_solver: BiCGStab used for the adjoint system.
        solver_name: Name of the fixed-point solver, used in messages.
        absolute_eval: If True, the thresholds of linear_solver are absolute.
            If False, they are relative to ||dL/dx*||^2.
    """

    residuals: tuple[torch.Tensor, ...]
    x_leaves: tuple[torch.Tensor, ...]
    linear_solver: BiCGStabSolver
    solver_name: str
    absolute_eval: bool

    def solve(
        self, grad_outputs: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        """Solve (dR/dx)^T w = grad_outputs at the converged point x*.

        The residual is not evaluated again: the vector-Jacobian products
        use the graph of R built in attach_fixed_point_adjoint_gradient,
        which the outer backward traverses afterwards, so it is retained.

        BiCGStab is not guaranteed to converge for this nonsymmetric system.
        See _check_adjoint_solution for how the result is handled.
        """
        R_tensors = self.residuals
        x_tensors = self.x_leaves
        sizes = [t.numel() for t in x_tensors]
        fixed_point_adjoint_key = (
            _FixedPointAdjointParameters._FIXED_POINT_ADJOINT_KEY
        )

        def _unpack(packed: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return tuple(
                t.reshape(x.shape)
                for t, x in zip(packed.split(sizes), x_tensors, strict=True)
            )

        def _pack(tensors: tuple[torch.Tensor, ...]) -> torch.Tensor:
            return torch.cat([t.reshape(-1) for t in tensors])

        def rmatvec(
            v: IPhlowerTensorCollections,
            update_keys: list[str],
            operator_keys: list[str] | None = None,
        ) -> IPhlowerTensorCollections:
            grads = torch.autograd.grad(
                R_tensors,
                x_tensors,
                grad_outputs=_unpack(v[fixed_point_adjoint_key].to_tensor()),
                retain_graph=True,
                allow_unused=True,
            )
            grads = tuple(
                torch.zeros_like(x) if g is None else g
                for g, x in zip(grads, x_tensors, strict=True)
            )
            return phlower_tensor_collection(
                {fixed_point_adjoint_key: _pack(grads)}
            )

        rhs = _pack(grad_outputs)
        rhs_norm = torch.linalg.norm(rhs)

        if rhs_norm == 0:
            return tuple(torch.zeros_like(x) for x in x_tensors)

        if self.absolute_eval:
            rhs_norm = 1.0

        # Without absolute_eval, solve for the unit-norm right-hand side so
        # that the thresholds of BiCGStab do not depend on the scale of the
        # loss; the solution is scaled back below.
        # Adjoint variables have units of dL/dx, so they are kept
        # dimensionless.
        b = phlower_tensor_collection({fixed_point_adjoint_key: rhs / rhs_norm})
        w0 = phlower_tensor_collection(
            {fixed_point_adjoint_key: torch.zeros_like(rhs)}
        )

        self.linear_solver.zero_residuals()
        (w,) = _bicgstab_core(rmatvec, b, w0, self.linear_solver)
        _check_adjoint_solution(w, self.linear_solver, self.solver_name)
        return _unpack(w * rhs_norm)


class _FixedPointAdjointIdentity(torch.autograd.Function):
    """Identity in forward; the backward solves the adjoint system.

    Applied to z = x* - R(x*), the returned w with
    (dR/dx)^T w = grad_output then propagates through z to every tensor R
    depends on, including tensors held inside the problem.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        adjoint: _FixedPointAdjointContext,
        *tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        ctx.adjoint = adjoint
        return tuple(t.view_as(t) for t in tensors)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        *grad_outputs: torch.Tensor,
    ) -> tuple:
        return (None, *ctx.adjoint.solve(grad_outputs))


def _check_adjoint_solution(
    w: torch.Tensor,
    fixed_point_adjoint_solver: BiCGStabSolver,
    solver_name: str,
) -> None:
    """Decide whether the adjoint solution can be used for the gradient.

    Raises:
        FloatingPointError: If BiCGStab diverged or broke down, or if the
            solution contains NaN or Inf. Such a solution is not a usable
            approximation, so the gradient is not returned.

    If BiCGStab only reached the maximum number of iterations, a warning is
    logged and the approximate solution is used.
    """
    if fixed_point_adjoint_solver.get_diverged():
        raise FloatingPointError(
            f"{solver_name} solver: the adjoint solve diverged or broke "
            "down. The Jacobian of the residual may be singular or "
            "ill-conditioned at the returned values."
        )
    if not torch.isfinite(w).all():
        raise FloatingPointError(
            f"{solver_name} solver encountered NaN or Inf in the adjoint "
            "solution. The Jacobian of the residual may be singular at the "
            "returned values."
        )
    if not fixed_point_adjoint_solver.get_converged():
        _logger.warning(
            f"{solver_name} solver: the adjoint solve did not converge in "
            f"{fixed_point_adjoint_solver._max_iterations} iterations. "
            "The approximate solution is used for the gradient."
        )


def _depends_on_other_than(
    outputs: tuple[torch.Tensor, ...],
    leaves: tuple[torch.Tensor, ...],
    inputs: tuple[torch.Tensor, ...],
) -> bool:
    """Whether outputs depend on a tensor requiring grad other than leaves.

    The graph is searched from outputs until such a tensor is found: a leaf
    (e.g. a parameter inside the problem) or one of inputs that requires
    grad. Stopping at inputs keeps the search inside the graph of R, without
    going into the graph upstream of them (e.g. previous time steps).
    """
    leaf_ids = {id(t) for t in leaves}
    input_nodes = {t.grad_fn for t in inputs if t.grad_fn is not None}
    stack = [t.grad_fn for t in outputs if t.grad_fn is not None]
    visited = set()
    while stack:
        node = stack.pop()
        if node is None or node in visited:
            continue
        if node in input_nodes:
            return True
        visited.add(node)
        variable = getattr(node, "variable", None)
        if variable is not None:
            # AccumulateGrad node of a leaf tensor
            if id(variable) not in leaf_ids:
                return True
            continue
        stack.extend(next_node for next_node, _ in node.next_functions)
    return False


def attach_fixed_point_adjoint_gradient(
    problem: IOptimizeProblem,
    initial_values: IPhlowerTensorCollections,
    x_star: IPhlowerTensorCollections,
    *,
    keys: list[str],
    operator_keys: list[str] | None,
    fixed_point_adjoint_solver: BiCGStabSolver,
    solver_name: str,
    absolute_eval: bool,
) -> IPhlowerTensorCollections:
    """Attach the implicit-function gradient to the converged values x*.

    Returns x* unchanged in value. Its gradient is
    dL/dtheta = w^T d(x - R)/dtheta with (dR/dx)^T w = dL/dx*.

    R is evaluated once here, at x* made a leaf that requires grad, so that
    its graph serves both the gradient with respect to theta and the
    vector-Jacobian products of the adjoint solve.
    """
    x_leaf = phlower_tensor_collection({k: x_star[k].detach() for k in keys})
    for k in keys:
        x_leaf[k].to_tensor().requires_grad_(True)
    with torch.enable_grad():
        R = problem.gradient(
            initial_values | x_leaf,
            update_keys=keys,
            operator_keys=operator_keys,
        )
        z = phlower_tensor_collection({k: x_star[k] - R[k] for k in keys})

    R_tensors = tuple(R[k].to_tensor() for k in keys)
    x_tensors = tuple(x_leaf[k].to_tensor() for k in keys)
    input_tensors = tuple(v.to_tensor() for v in initial_values.values())
    if not _depends_on_other_than(R_tensors, x_tensors, input_tensors):
        return x_star

    # Keep the converged values while gradients flow through z.
    out = phlower_tensor_collection(
        {k: x_star[k] + (z[k] - z[k].detach()) for k in keys}
    )
    adjoint = _FixedPointAdjointContext(
        residuals=R_tensors,
        x_leaves=x_tensors,
        linear_solver=fixed_point_adjoint_solver,
        solver_name=solver_name,
        absolute_eval=absolute_eval,
    )
    tensors = _FixedPointAdjointIdentity.apply(
        adjoint, *[out[k].to_tensor() for k in keys]
    )
    return phlower_tensor_collection(
        {
            k: PhlowerTensor(
                t,
                dimension_tensor=out[k].dimension,
                is_time_series=out[k].is_time_series,
                is_voxel=out[k].is_voxel,
            )
            for k, t in zip(keys, tensors, strict=True)
        }
    )
