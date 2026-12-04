"""Tests for the adjoint (implicit) gradient of the BB solver."""

from __future__ import annotations

import logging

import pytest
import torch

from phlower.nn._iteration_solvers._barzilai_borwein_solver import (
    BarzilaiBorweinSolver,
)
from phlower.settings._iteration_solver_setting import (
    BarzilaiBoweinSolverSetting,
)
from tests.test_nn.test_iteration_solver._fixed_point_adjoint_problem import (
    KEYS,
    MEMORY_TEST_CONVERGENCE_THRESHOLD,
    adjoint_gradients,
    clear_cache,
    make_initials,
    make_parameters,
    make_problem,
    reference_gradients,
    run_scalar_affine,
    solve_and_differentiate,
    solve_and_differentiate_memory_test,
)

_BB_TYPES = ["short", "long"]


def _make_solver(
    exact_backward_flag: bool, bb_type: str
) -> BarzilaiBorweinSolver:
    return BarzilaiBorweinSolver(
        max_iterations=200,
        convergence_threshold=1.0e-13,
        divergence_threshold=1.0e8,
        update_keys=KEYS,
        bb_type=bb_type,
        exact_backward_flag=exact_backward_flag,
        adjoint_convergence_threshold=1.0e-24,
    )


@pytest.mark.parametrize("bb_type", _BB_TYPES)
def test__adjoint_gradient_matches_dense_implicit_gradient(bb_type: str):
    _, adjoint = solve_and_differentiate(_make_solver(False, bb_type))
    reference = reference_gradients(_make_solver(True, bb_type))

    for key in reference:
        assert adjoint[key] is not None
        assert reference[key] is not None

        torch.testing.assert_close(
            adjoint[key], reference[key], rtol=1e-8, atol=1e-10, msg=key
        )


@pytest.mark.parametrize("bb_type", _BB_TYPES)
def test__adjoint_gradient_matches_unrolled_gradient(bb_type: str):
    _, unrolled = solve_and_differentiate(_make_solver(True, bb_type))
    _, adjoint = solve_and_differentiate(_make_solver(False, bb_type))

    for key in unrolled:
        torch.testing.assert_close(
            adjoint[key], unrolled[key], rtol=1e-6, atol=1e-9, msg=key
        )


@pytest.mark.parametrize("bb_type", _BB_TYPES)
def test__adjoint_keeps_forward_values(bb_type: str):
    unrolled, _ = solve_and_differentiate(_make_solver(True, bb_type))
    adjoint, _ = solve_and_differentiate(_make_solver(False, bb_type))

    for key in KEYS:
        torch.testing.assert_close(
            adjoint[key].to_tensor(), unrolled[key].to_tensor()
        )


def test__adjoint_output_does_not_require_grad_without_parameters():
    params = make_parameters(requires_grad=False)
    initials = make_initials(params)
    problem = make_problem(params, initials)

    result = _make_solver(False, "short").run(initials, problem)

    assert all(not result[k].to_tensor().requires_grad for k in KEYS)


def test__adjoint_output_does_not_require_grad_under_no_grad():
    params = make_parameters()
    initials = make_initials(params)
    problem = make_problem(params, initials)

    with torch.no_grad():
        result = _make_solver(False, "short").run(initials, problem)

    assert all(not result[k].to_tensor().requires_grad for k in KEYS)


@pytest.mark.gpu_test
@pytest.mark.parametrize("bb_type", _BB_TYPES)
def test__check_memory_usage(bb_type: str):
    def make_solver(exact_backward_flag: bool) -> BarzilaiBorweinSolver:
        return BarzilaiBorweinSolver(
            max_iterations=200,
            convergence_threshold=MEMORY_TEST_CONVERGENCE_THRESHOLD,
            divergence_threshold=1.0e8,
            update_keys=KEYS,
            bb_type=bb_type,
            exact_backward_flag=exact_backward_flag,
        )

    clear_cache()
    _, _ = solve_and_differentiate_memory_test(make_solver(False))
    low_memory_max_allocated = torch.cuda.max_memory_allocated() / 1024**2
    del _

    clear_cache()
    _, _ = solve_and_differentiate_memory_test(make_solver(True))
    max_allocated = torch.cuda.max_memory_allocated() / 1024**2
    del _

    assert (
        low_memory_max_allocated * 1.05 < max_allocated
        or not torch.cuda.is_available()
    )


@pytest.mark.parametrize("bb_type", _BB_TYPES)
@pytest.mark.parametrize("a", [3.0, 0.5])
def test__adjoint_gradient_of_scalar_problem(bb_type: str, a: float):
    # The adjoint system is scalar, which used to break BiCGStab down.
    solver = BarzilaiBorweinSolver(
        max_iterations=20,
        convergence_threshold=1.0e-12,
        divergence_threshold=1.0e8,
        update_keys=["x"],
        bb_type=bb_type,
        exact_backward_flag=False,
    )
    result, theta = run_scalar_affine(solver, a)

    (gradient,) = torch.autograd.grad(result.sum(), theta)

    torch.testing.assert_close(
        gradient, torch.tensor([1.0 / a], dtype=torch.float64)
    )


def _make_adjoint_solver(
    **adjoint_kwargs: float | bool,
) -> BarzilaiBorweinSolver:
    return BarzilaiBorweinSolver(
        max_iterations=200,
        convergence_threshold=1.0e-13,
        divergence_threshold=1.0e8,
        update_keys=KEYS,
        exact_backward_flag=False,
        **adjoint_kwargs,
    )


def test__adjoint_not_converged_warns_and_uses_approximation(
    caplog: pytest.LogCaptureFixture,
):
    solver = _make_adjoint_solver(
        adjoint_max_iterations=2,
        adjoint_convergence_threshold=1.0e-30,
    )

    with caplog.at_level(logging.WARNING, logger="phlower"):
        grads = adjoint_gradients(solver)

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
        adjoint_gradients(solver)

    assert solver._fixed_point_adjoint_solver.get_diverged()


def test__adjoint_zero_loss_gradient_does_not_warn(
    caplog: pytest.LogCaptureFixture,
):
    solver = _make_adjoint_solver()

    with caplog.at_level(logging.WARNING, logger="phlower"):
        grads = adjoint_gradients(solver, loss_scale=0.0)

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
    reference = adjoint_gradients(
        _make_adjoint_solver(
            adjoint_convergence_threshold=1.0e-24, absolute_eval=False
        )
    )
    scaled = adjoint_gradients(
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
        update_keys=KEYS,
        exact_backward_flag=exact_backward_flag,
        adjoint_max_iterations=7,
    )

    solver = BarzilaiBorweinSolver.from_setting(setting)

    assert solver._exact_backward_flag is exact_backward_flag
    if exact_backward_flag:
        assert solver._fixed_point_adjoint_solver is None
    else:
        assert solver._fixed_point_adjoint_solver._max_iterations == 7
