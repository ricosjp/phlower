"""Tests for the adjoint (implicit) gradient of the BB solver."""

from __future__ import annotations

import logging

import pytest
import torch
from phlower_tensor import phlower_tensor
from phlower_tensor.collections import (
    IPhlowerTensorCollections,
    phlower_tensor_collection,
)

from phlower.nn._group_module import _GroupOptimizeProblem
from phlower.nn._iteration_solvers._barzilai_borwein_solver import (
    BarzilaiBorweinSolver,
)
from phlower.settings._iteration_solver_setting import (
    BarzilaiBoweinSolverSetting,
)

_DT = 0.1
_N = 3
_KEYS = ["u", "v"]
_BB_TYPES = ["short", "long"]


def _make_parameters(requires_grad: bool = True) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(
            *shape, generator=generator, dtype=torch.float64
        ).requires_grad_(requires_grad)

    return {
        "A": rand(_N, _N),
        "B": rand(_N, _N),
        "c": rand(1),
        "f": rand(_N, 1),
        "u0": rand(_N, 1),
        "v0": rand(_N, 1),
    }


def _make_initials(
    params: dict[str, torch.Tensor],
) -> IPhlowerTensorCollections:
    # "f" is an input that is not updated by the solver.
    return phlower_tensor_collection(
        {
            "u": phlower_tensor(params["u0"]),
            "v": phlower_tensor(params["v0"]),
            "f": phlower_tensor(params["f"]),
        }
    )


def _make_problem(
    params: dict[str, torch.Tensor], initials: IPhlowerTensorCollections
) -> _GroupOptimizeProblem:
    # Implicit Euler step of a coupled nonlinear system.
    # "A", "B" and "c" are only visible inside the problem.
    def step_forward(
        h: IPhlowerTensorCollections,
    ) -> IPhlowerTensorCollections:
        u = h["u"].to_tensor()
        v = h["v"].to_tensor()
        f = h["f"].to_tensor()
        du = torch.tanh(params["A"] @ u + params["c"] * v) + f
        dv = torch.sin(params["B"] @ v) - 0.5 * u * u
        return phlower_tensor_collection(
            {
                "u": phlower_tensor(u + _DT * du),
                "v": phlower_tensor(v + _DT * dv),
            }
        )

    return _GroupOptimizeProblem(
        initials=initials, step_forward=step_forward, steady_mode=False
    )


def _make_solver(
    exact_backward_flag: bool, bb_type: str
) -> BarzilaiBorweinSolver:
    return BarzilaiBorweinSolver(
        max_iterations=200,
        convergence_threshold=1.0e-13,
        divergence_threshold=1.0e8,
        update_keys=_KEYS,
        bb_type=bb_type,
        exact_backward_flag=exact_backward_flag,
        adjoint_convergence_threshold=1.0e-24,
    )


def _loss(result: IPhlowerTensorCollections) -> torch.Tensor:
    u = result["u"].to_tensor()
    v = result["v"].to_tensor()
    weight = torch.arange(1, _N + 1, dtype=u.dtype).reshape(_N, 1)
    return (u * weight).sum() + (v * v).sum()


def _solve_and_differentiate(
    exact_backward_flag: bool, bb_type: str
) -> tuple[IPhlowerTensorCollections, dict[str, torch.Tensor]]:
    params = _make_parameters()
    initials = _make_initials(params)
    problem = _make_problem(params, initials)
    solver = _make_solver(exact_backward_flag, bb_type)

    result = solver.run(initials, problem)
    assert solver.get_converged()

    grads = torch.autograd.grad(_loss(result), list(params.values()))
    return result, dict(zip(params.keys(), grads, strict=True))


def _reference_gradients(bb_type: str) -> dict[str, torch.Tensor]:
    """Implicit gradient from the dense Jacobian at the converged point."""
    params = _make_parameters()
    initials = _make_initials(params)
    problem = _make_problem(params, initials)
    with torch.no_grad():
        result = _make_solver(True, bb_type).run(initials, problem)

    x_star = {k: result[k].to_tensor().detach() for k in _KEYS}
    sizes = [x_star[k].numel() for k in _KEYS]

    def residual(packed: torch.Tensor) -> torch.Tensor:
        x = {
            k: t.reshape(x_star[k].shape)
            for k, t in zip(_KEYS, packed.split(sizes), strict=True)
        }
        R = problem.gradient(
            initials | phlower_tensor_collection(x), update_keys=_KEYS
        )
        return torch.cat([R[k].to_tensor().reshape(-1) for k in _KEYS])

    packed = torch.cat([x_star[k].reshape(-1) for k in _KEYS])
    jacobian = torch.autograd.functional.jacobian(residual, packed)

    packed_leaf = packed.clone().requires_grad_(True)
    x_leaf = {
        k: t.reshape(x_star[k].shape)
        for k, t in zip(_KEYS, packed_leaf.split(sizes), strict=True)
    }
    (dloss_dx,) = torch.autograd.grad(
        _loss(phlower_tensor_collection(x_leaf)), packed_leaf
    )
    adjoint = torch.linalg.solve(jacobian.T, dloss_dx)

    grads = torch.autograd.grad(
        residual(packed), list(params.values()), grad_outputs=-adjoint
    )
    return dict(zip(params.keys(), grads, strict=True))


@pytest.mark.parametrize("bb_type", _BB_TYPES)
def test__adjoint_gradient_matches_dense_implicit_gradient(bb_type: str):
    _, adjoint = _solve_and_differentiate(False, bb_type)
    reference = _reference_gradients(bb_type)

    for key in reference:
        torch.testing.assert_close(
            adjoint[key], reference[key], rtol=1e-8, atol=1e-10, msg=key
        )


@pytest.mark.parametrize("bb_type", _BB_TYPES)
def test__adjoint_gradient_matches_unrolled_gradient(bb_type: str):
    _, unrolled = _solve_and_differentiate(True, bb_type)
    _, adjoint = _solve_and_differentiate(False, bb_type)

    for key in unrolled:
        torch.testing.assert_close(
            adjoint[key], unrolled[key], rtol=1e-6, atol=1e-9, msg=key
        )


@pytest.mark.parametrize("bb_type", _BB_TYPES)
def test__adjoint_keeps_forward_values(bb_type: str):
    unrolled, _ = _solve_and_differentiate(True, bb_type)
    adjoint, _ = _solve_and_differentiate(False, bb_type)

    for key in _KEYS:
        torch.testing.assert_close(
            adjoint[key].to_tensor(), unrolled[key].to_tensor()
        )


def test__adjoint_output_does_not_require_grad_without_parameters():
    params = _make_parameters(requires_grad=False)
    initials = _make_initials(params)
    problem = _make_problem(params, initials)

    result = _make_solver(False, "short").run(initials, problem)

    assert all(not result[k].to_tensor().requires_grad for k in _KEYS)


def test__adjoint_output_does_not_require_grad_under_no_grad():
    params = _make_parameters()
    initials = _make_initials(params)
    problem = _make_problem(params, initials)

    with torch.no_grad():
        result = _make_solver(False, "short").run(initials, problem)

    assert all(not result[k].to_tensor().requires_grad for k in _KEYS)


def _make_adjoint_solver(
    **adjoint_kwargs: float | bool,
) -> BarzilaiBorweinSolver:
    return BarzilaiBorweinSolver(
        max_iterations=200,
        convergence_threshold=1.0e-13,
        divergence_threshold=1.0e8,
        update_keys=_KEYS,
        exact_backward_flag=False,
        **adjoint_kwargs,
    )


def _adjoint_gradients(
    solver: BarzilaiBorweinSolver, loss_scale: float = 1.0
) -> dict[str, torch.Tensor]:
    params = _make_parameters()
    initials = _make_initials(params)
    problem = _make_problem(params, initials)

    result = solver.run(initials, problem)
    assert solver.get_converged()

    loss = _loss(result) * loss_scale
    grads = torch.autograd.grad(loss, list(params.values()))
    return dict(zip(params.keys(), grads, strict=True))


def test__adjoint_not_converged_warns_and_uses_approximation(
    caplog: pytest.LogCaptureFixture,
):
    solver = _make_adjoint_solver(
        adjoint_max_iterations=2,
        adjoint_convergence_threshold=1.0e-30,
    )

    with caplog.at_level(logging.WARNING, logger="phlower"):
        grads = _adjoint_gradients(solver)

    assert not solver._fixed_point_adjoint_solver.get_converged()
    assert not solver._fixed_point_adjoint_solver.get_diverged()
    assert "adjoint solve did not converge" in caplog.text
    for key, grad in grads.items():
        assert torch.isfinite(grad).all(), key


def test__adjoint_divergence_raises():
    # Any residual left after the first BiCGStab iteration is above this
    # divergence threshold, so the adjoint solve is reported as diverged.
    solver = _make_adjoint_solver(
        adjoint_convergence_threshold=1.0e-24,
        adjoint_divergence_threshold=1.0e-30,
    )

    with pytest.raises(FloatingPointError, match="diverged or broke down"):
        _adjoint_gradients(solver)

    assert solver._fixed_point_adjoint_solver.get_diverged()


def test__adjoint_zero_loss_gradient_does_not_warn(
    caplog: pytest.LogCaptureFixture,
):
    solver = _make_adjoint_solver()

    with caplog.at_level(logging.WARNING, logger="phlower"):
        grads = _adjoint_gradients(solver, loss_scale=0.0)

    assert "adjoint solve" not in caplog.text
    for key, grad in grads.items():
        assert torch.count_nonzero(grad) == 0, key


@pytest.mark.parametrize("loss_scale", [1.0e-10, 1.0e10])
def test__relative_adjoint_gradient_does_not_depend_on_loss_scale(
    loss_scale: float,
):
    # With absolute_eval=False, the thresholds are relative to ||dL/dx*||,
    # so a small loss does not stop the adjoint solve early with zero
    # gradients.
    reference = _adjoint_gradients(
        _make_adjoint_solver(
            adjoint_convergence_threshold=1.0e-24, absolute_eval=False
        )
    )
    scaled = _adjoint_gradients(
        _make_adjoint_solver(
            adjoint_convergence_threshold=1.0e-24, absolute_eval=False
        ),
        loss_scale=loss_scale,
    )

    for key in reference:
        torch.testing.assert_close(
            scaled[key],
            reference[key] * loss_scale,
            rtol=1e-8,
            atol=1e-12 * loss_scale,
            msg=key,
        )


@pytest.mark.parametrize("exact_backward_flag", [True, False])
def test__exact_backward_flag_from_setting(exact_backward_flag: bool):
    setting = BarzilaiBoweinSolverSetting(
        update_keys=_KEYS,
        exact_backward_flag=exact_backward_flag,
        adjoint_max_iterations=7,
    )

    solver = BarzilaiBorweinSolver.from_setting(setting)

    assert solver._exact_backward_flag is exact_backward_flag
    if exact_backward_flag:
        assert solver._fixed_point_adjoint_solver is None
    else:
        assert solver._fixed_point_adjoint_solver._max_iterations == 7
