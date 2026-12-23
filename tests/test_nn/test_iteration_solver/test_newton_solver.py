"""Tests for the Jacobian-free Newton-Krylov solver."""

from __future__ import annotations

import logging

import pytest
import torch
from phlower_tensor import phlower_tensor
from phlower_tensor.collections import (
    IPhlowerTensorCollections,
    phlower_tensor_collection,
)

from phlower.nn._interface_iteration_solver import IOptimizeProblem
from phlower.nn._iteration_solvers import get_iteration_solver
from phlower.nn._iteration_solvers._newton_solver import NewtonSolver


class CubicResidualProblem(IOptimizeProblem):
    """R(x) = A x + c * x**3 - b with a nonsymmetric A."""

    def __init__(self, a: torch.Tensor, x_star: torch.Tensor, c: float) -> None:
        self._a = a
        self._c = c
        self._b = a @ x_star + c * x_star**3

    def residual_tensor(self, x: torch.Tensor) -> torch.Tensor:
        return self._a @ x + self._c * x**3 - self._b

    def step_forward(
        self, h: IPhlowerTensorCollections
    ) -> IPhlowerTensorCollections:
        return phlower_tensor_collection({})

    def gradient(
        self,
        value: IPhlowerTensorCollections,
        update_keys: list[str],
        operator_keys: list[str] | None = None,
    ) -> IPhlowerTensorCollections:
        x = value["x"].to_tensor()
        return phlower_tensor_collection(
            {"x": phlower_tensor(self.residual_tensor(x))}
        )


class CoupledProblem(IOptimizeProblem):
    """Two keys coupled through the residual.

    R_u = u + 0.5 * v**2 - 1,   R_v = v - 0.3 * u * v - 0.5
    """

    def step_forward(
        self, h: IPhlowerTensorCollections
    ) -> IPhlowerTensorCollections:
        return phlower_tensor_collection({})

    def gradient(
        self,
        value: IPhlowerTensorCollections,
        update_keys: list[str],
        operator_keys: list[str] | None = None,
    ) -> IPhlowerTensorCollections:
        u = value["u"].to_tensor()
        v = value["v"].to_tensor()
        return phlower_tensor_collection(
            {
                "u": phlower_tensor(u + 0.5 * v**2 - 1.0),
                "v": phlower_tensor(v - 0.3 * u * v - 0.5),
            }
        )


def _solver(keys: list[str], **kwargs) -> NewtonSolver:
    return NewtonSolver(
        max_iterations=kwargs.pop("max_iterations", 20),
        convergence_threshold=kwargs.pop("convergence_threshold", 1e-6),
        divergence_threshold=1e6,
        update_keys=keys,
        **kwargs,
    )


@pytest.mark.parametrize(
    "dtype, threshold", [(torch.float32, 1e-5), (torch.float64, 1e-10)]
)
def test_newton_converges_nonsymmetric_cubic(
    dtype: torch.dtype, threshold: float
) -> None:
    a = torch.tensor([[0.7, 0.25], [0.15, 0.9]], dtype=dtype)
    x_star = torch.tensor([[1.1], [0.6]], dtype=dtype)
    problem = CubicResidualProblem(a, x_star, c=0.35)
    x0 = torch.zeros((2, 1), dtype=dtype)

    solver = _solver(["x"], convergence_threshold=threshold)
    result = solver.run(
        phlower_tensor_collection({"x": phlower_tensor(x0)}), problem
    )

    actual = result["x"].to_tensor()
    torch.testing.assert_close(actual, x_star, rtol=1e-4, atol=1e-4)
    assert solver.get_converged()
    # Newton converges in far fewer iterations than fixed-point methods.
    assert solver.get_n_iterated() <= 10


def test_newton_converges_coupled_keys() -> None:
    dtype = torch.float64
    solver = _solver(["u", "v"], convergence_threshold=1e-10)
    init = phlower_tensor_collection(
        {
            "u": phlower_tensor(torch.zeros(3, 1, dtype=dtype)),
            "v": phlower_tensor(torch.zeros(3, 1, dtype=dtype)),
        }
    )
    problem = CoupledProblem()
    result = solver.run(init, problem)

    R = problem.gradient(result, update_keys=["u", "v"])
    for k in ["u", "v"]:
        assert torch.linalg.norm(R[k].to_tensor()).item() < 1e-8
    assert solver.get_converged()


@pytest.mark.parametrize("exact_backward_flag", [True, False])
def test_newton_gradient_matches_analytic(exact_backward_flag: bool) -> None:
    """R(x) = A x + c x**3 - b(theta) with b = theta. dx*/dtheta = J^-1."""
    dtype = torch.float64
    a = torch.tensor([[2.0, 0.3], [0.1, 1.5]], dtype=dtype)
    c = 0.2
    theta = torch.tensor([[1.0], [0.5]], dtype=dtype, requires_grad=True)

    class ParamProblem(CubicResidualProblem):
        def residual_tensor(self, x: torch.Tensor) -> torch.Tensor:
            return a @ x + c * x**3 - theta

    problem = ParamProblem(a, torch.zeros(2, 1, dtype=dtype), c)
    solver = _solver(
        ["x"],
        convergence_threshold=1e-12,
        exact_backward_flag=exact_backward_flag,
    )
    result = solver.run(
        phlower_tensor_collection(
            {"x": phlower_tensor(torch.zeros(2, 1, dtype=dtype))}
        ),
        problem,
    )
    x = result["x"].to_tensor()
    x.sum().backward()

    J = a + torch.diag(3.0 * c * x.detach().reshape(-1) ** 2)
    expected = torch.linalg.solve(J.T, torch.ones(2, 1, dtype=dtype))
    torch.testing.assert_close(theta.grad, expected, rtol=1e-6, atol=1e-8)


# region common forward behavior


class AffineResidualProblem(IOptimizeProblem):
    """One-dimensional R(x, theta) = a*x - theta."""

    def __init__(self, a: float, theta: torch.Tensor) -> None:
        self._a = a
        self._theta = theta

    def step_forward(
        self, h: IPhlowerTensorCollections
    ) -> IPhlowerTensorCollections:
        return phlower_tensor_collection({})

    def gradient(
        self,
        h: IPhlowerTensorCollections,
        update_keys: list[str],
        operator_keys: list[str] | None = None,
    ) -> IPhlowerTensorCollections:
        x = h["x"].to_tensor()
        return phlower_tensor_collection(
            {"x": phlower_tensor(self._a * x - self._theta)}
        )


@pytest.mark.parametrize(
    "x0, theta, stage",
    [
        (float("nan"), 1.0, "initial values"),
        (0.0, float("nan"), "residual"),
        (0.0, float("inf"), "residual"),
    ],
)
def test_newton_raises_floating_point_error_for_nonfinite_values(
    x0: float, theta: float, stage: str
) -> None:
    problem = AffineResidualProblem(a=2.0, theta=torch.tensor([theta]))
    solver = _solver(["x"], max_iterations=10)
    inputs = phlower_tensor_collection({"x": phlower_tensor([x0])})

    with pytest.raises(FloatingPointError, match=f"Newton.*{stage}"):
        solver.run(inputs, problem)

    assert solver._iterated_state.is_diverged


@pytest.mark.parametrize("exit_before_update_when_diverged", [True, False])
def test_newton_exit_before_update_when_diverged(
    exit_before_update_when_diverged: bool,
) -> None:
    # ||R(0)|| = 1000 exceeds the divergence threshold at the first iteration.
    problem = AffineResidualProblem(a=2.0, theta=torch.tensor([1000.0]))
    solver = NewtonSolver(
        max_iterations=10,
        convergence_threshold=1e-5,
        divergence_threshold=10.0,
        update_keys=["x"],
        exit_before_update_when_diverged=exit_before_update_when_diverged,
    )
    inputs = phlower_tensor_collection({"x": phlower_tensor([0.0])})

    actual = solver.run(inputs, problem)["x"].to_tensor()

    assert solver.get_n_iterated() == 1
    assert not solver.get_converged()
    # Without exiting, the Newton step x = theta / a is adopted. It is exact
    # only up to the finite-difference error of J v (about 3.5e-4 in
    # float32).
    expected = 0.0 if exit_before_update_when_diverged else 500.0
    torch.testing.assert_close(
        actual, torch.tensor([expected]), rtol=1e-3, atol=0.0
    )


def test_newton_stops_at_max_iterations() -> None:
    a = torch.tensor([[0.7, 0.25], [0.15, 0.9]], dtype=torch.float64)
    x_star = torch.tensor([[1.1], [0.6]], dtype=torch.float64)
    problem = CubicResidualProblem(a, x_star, c=0.35)
    solver = _solver(["x"], max_iterations=2, convergence_threshold=1e-14)

    result = solver.run(
        phlower_tensor_collection(
            {"x": phlower_tensor(torch.zeros(2, 1, dtype=torch.float64))}
        ),
        problem,
    )

    assert solver.get_n_iterated() == 2
    assert not solver.get_converged()
    assert torch.isfinite(result["x"].to_tensor()).all()


def test_newton_registered_as_newton() -> None:
    assert get_iteration_solver("newton") is NewtonSolver


# endregion


# region Newton specific behavior


class ScaledCubicResidualProblem(CubicResidualProblem):
    """R(x) = A x + c * x**3 / s**2 - b, whose root x* is of order s."""

    def __init__(
        self, a: torch.Tensor, x_star: torch.Tensor, c: float, scale: float
    ) -> None:
        self._scale = scale
        super().__init__(a, x_star, c)
        self._b = a @ x_star + c * x_star**3 / scale**2

    def residual_tensor(self, x: torch.Tensor) -> torch.Tensor:
        return self._a @ x + self._c * x**3 / self._scale**2 - self._b


@pytest.mark.parametrize("scale", [1.0, 1.0e3])
def test_newton_converges_for_large_values_in_float32(scale: float) -> None:
    # The finite-difference step is relative to ||x|| + ||R||. A fixed step
    # such as 1e-8 is lost in float32 rounding, which makes J v zero.
    dtype = torch.float32
    a = torch.tensor([[0.7, 0.25], [0.15, 0.9]], dtype=dtype)
    x_star = scale * torch.tensor([[1.1], [0.6]], dtype=dtype)
    problem = ScaledCubicResidualProblem(a, x_star, c=0.35, scale=scale)

    solver = _solver(
        ["x"], max_iterations=30, convergence_threshold=1e-4 * scale
    )
    result = solver.run(
        phlower_tensor_collection(
            {"x": phlower_tensor(torch.zeros(2, 1, dtype=dtype))}
        ),
        problem,
    )

    assert solver.get_converged()
    torch.testing.assert_close(
        result["x"].to_tensor(), x_star, rtol=1e-3, atol=0.0
    )


def test_newton_converges_quadratically_in_float64() -> None:
    dtype = torch.float64
    a = torch.tensor([[0.7, 0.25], [0.15, 0.9]], dtype=dtype)
    x_star = torch.tensor([[1.1], [0.6]], dtype=dtype)
    problem = CubicResidualProblem(a, x_star, c=0.35)

    def error_after(n: int) -> float:
        # Tight linear solves, so that the Newton steps are nearly exact.
        solver = _solver(
            ["x"],
            max_iterations=n,
            convergence_threshold=1e-300,
            linear_max_iterations=20,
            linear_convergence_threshold=1e-20,
        )
        result = solver.run(
            phlower_tensor_collection(
                {"x": phlower_tensor(torch.zeros(2, 1, dtype=dtype))}
            ),
            problem,
        )
        return torch.linalg.norm(result["x"].to_tensor() - x_star).item()

    errors = [error_after(n) for n in range(1, 9)]

    checked = 0
    for e_k, e_next in zip(errors, errors[1:], strict=False):
        # Above the floor of the finite-difference error.
        if e_k < 0.1 and e_next > 1e-12:
            # e_{k+1} <= C e_k^2, with a small linear term for the
            # finite-difference error of J.
            assert e_next <= 10.0 * e_k**2 + 1e-6 * e_k, errors
            checked += 1
    assert checked >= 2, errors
    assert errors[-1] < 1e-10, errors


def _random_cubic_problem(n: int = 12) -> tuple[CubicResidualProblem, int]:
    generator = torch.Generator().manual_seed(3)
    dtype = torch.float64
    # Diagonal spread over [0.5, 1.5], so that two BiCGStab iterations
    # cannot solve the Newton step.
    diag = 0.5 + torch.rand(n, generator=generator, dtype=dtype)
    a = torch.diag(diag) + 0.2 * torch.triu(
        torch.randn(n, n, generator=generator, dtype=dtype), diagonal=1
    )
    x_star = 0.5 * torch.randn(n, 1, generator=generator, dtype=dtype)
    return CubicResidualProblem(a, x_star, c=0.1), n


def test_newton_proceeds_when_linear_solve_does_not_converge(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Two BiCGStab iterations cannot solve the 12-dimensional Newton step,
    # but the approximate steps still reduce the residual.
    problem, n = _random_cubic_problem()
    solver = _solver(
        ["x"],
        max_iterations=100,
        convergence_threshold=1e-8,
        linear_max_iterations=2,
    )

    with caplog.at_level(logging.DEBUG, logger="phlower"):
        solver.run(
            phlower_tensor_collection(
                {"x": phlower_tensor(torch.zeros(n, 1, dtype=torch.float64))}
            ),
            problem,
        )

    assert solver.get_converged()
    assert "linear solve did not converge" in caplog.text
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert not any("linear solve" in r.getMessage() for r in warnings)


def test_newton_warns_when_linear_solve_diverges(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Any residual left after the first BiCGStab iteration is above this
    # divergence threshold, so the linear solve is reported as diverged.
    a = torch.tensor([[0.7, 0.25], [0.15, 0.9]], dtype=torch.float64)
    x_star = torch.tensor([[1.1], [0.6]], dtype=torch.float64)
    problem = CubicResidualProblem(a, x_star, c=0.35)
    solver = _solver(
        ["x"],
        max_iterations=3,
        linear_convergence_threshold=1e-30,
        linear_divergence_threshold=1e-30,
    )

    with caplog.at_level(logging.WARNING, logger="phlower"):
        solver.run(
            phlower_tensor_collection(
                {"x": phlower_tensor(torch.zeros(2, 1, dtype=torch.float64))}
            ),
            problem,
        )

    assert solver._linear_solver.get_diverged()
    assert "linear solve diverged or broke down" in caplog.text


def test_newton_keeps_values_when_initial_residual_is_zero() -> None:
    # Integer values, so that R(x0) is exactly zero.
    a = torch.tensor([[3.0, 2.0], [0.0, 4.0]], dtype=torch.float64)
    x0 = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    problem = CubicResidualProblem(a, x0, c=0.0)
    solver = _solver(["x"], convergence_threshold=1e-12)

    result = solver.run(
        phlower_tensor_collection({"x": phlower_tensor(x0.clone())}), problem
    )

    assert solver.get_converged()
    assert solver.get_n_iterated() == 1
    assert torch.equal(result["x"].to_tensor(), x0)


# endregion
