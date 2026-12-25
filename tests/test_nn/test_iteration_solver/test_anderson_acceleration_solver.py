import numpy as np
import pydantic
import pytest
import torch
from phlower_tensor import phlower_tensor
from phlower_tensor.collections import (
    IPhlowerTensorCollections,
    phlower_tensor_collection,
)

from phlower.nn._interface_iteration_solver import IOptimizeProblem
from phlower.nn._iteration_solvers import (
    _anderson_acceleration as anderson_module,
)
from phlower.nn._iteration_solvers import get_iteration_solver
from phlower.nn._iteration_solvers._anderson_acceleration import (
    AndersonAccelerationSolver,
)
from phlower.settings._iteration_solver_setting import (
    AndersonAccelerationSolverSetting,
)


class LinearResidualProblem(IOptimizeProblem):
    """R(x) = A x - b"""

    def __init__(self, A: np.ndarray, b: np.ndarray) -> None:
        self._A = phlower_tensor(tensor=A.astype(np.float32))
        self._b = phlower_tensor(tensor=b.astype(np.float32))

    def desired_solution(self) -> torch.Tensor:
        return torch.linalg.solve(self._A.to_tensor(), self._b.to_tensor())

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
        return phlower_tensor_collection({"x": self._A @ h["x"] - self._b})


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


def _quadratic_problem() -> LinearResidualProblem:
    # The plain fixed-point iteration x <- x - (Ax - b) diverges here
    # (eigenvalues of I - A are about -0.44 and -4.56), while Anderson
    # acceleration with memory_length >= 2 converges like GMRES.
    return LinearResidualProblem(
        A=np.array([[3.0, 2.0], [2.0, 4.0]]),
        b=np.array([[2.0], [5.0]]),
    )


@pytest.mark.parametrize(
    "array",
    [
        ([[5.0], [1.0]]),
        ([[-4.1], [-1.0]]),
        ([[3.1], [-10.0]]),
        ([[-12.0], [110.0]]),
    ],
)
@pytest.mark.parametrize("memory_length", [2, 10])
def test__can_converge_linear_problem(
    array: list[list[float]], memory_length: int
):
    solver = AndersonAccelerationSolver(
        max_iterations=100,
        convergence_threshold=1e-4,
        divergence_threshold=1e6,
        update_keys=["x"],
        memory_length=memory_length,
    )
    problem = _quadratic_problem()
    inputs = phlower_tensor_collection({"x": phlower_tensor(array)})

    actual = solver.run(inputs, problem).unique_item()

    np.testing.assert_array_almost_equal(
        actual.to_tensor(), problem.desired_solution(), decimal=4
    )
    assert solver.get_converged()
    # Anderson with m >= n terminates like GMRES on linear problems.
    assert solver.get_n_iterated() < 10


def test__can_converge_nonsymmetric_linear_problem():
    rng = np.random.default_rng(0)
    A = np.eye(5) * 3.0 + rng.uniform(-1.0, 1.0, size=(5, 5))
    b = rng.uniform(-1.0, 1.0, size=(5, 1))
    problem = LinearResidualProblem(A=A, b=b)
    solver = AndersonAccelerationSolver(
        max_iterations=100,
        convergence_threshold=1e-5,
        divergence_threshold=1e6,
        update_keys=["x"],
        memory_length=10,
        mixing=0.3,
    )
    inputs = phlower_tensor_collection(
        {"x": phlower_tensor(np.zeros((5, 1), dtype=np.float32))}
    )

    actual = solver.run(inputs, problem).unique_item()

    np.testing.assert_array_almost_equal(
        actual.to_tensor(), problem.desired_solution(), decimal=4
    )
    assert solver.get_converged()


@pytest.mark.parametrize("mixing", [1.0, 0.5])
def test__first_step_is_damped_fixed_point_step(mixing: float):
    solver = AndersonAccelerationSolver(
        max_iterations=1,
        convergence_threshold=1e-8,
        divergence_threshold=1e6,
        update_keys=["x"],
        mixing=mixing,
    )
    problem = _quadratic_problem()
    x0 = phlower_tensor([[5.0], [1.0]])
    inputs = phlower_tensor_collection({"x": x0})

    actual = solver.run(inputs, problem).unique_item()

    R0 = problem.gradient(inputs, update_keys=["x"])["x"]
    np.testing.assert_array_almost_equal(
        actual.to_tensor(), (x0 - mixing * R0).to_tensor()
    )
    assert solver.get_n_iterated() == 1


def test__gradient_flows_through_iterations():
    theta = torch.tensor([3.0], requires_grad=True)
    problem = AffineResidualProblem(a=2.0, theta=theta)
    solver = AndersonAccelerationSolver(
        max_iterations=20,
        convergence_threshold=1e-5,
        divergence_threshold=1e6,
        update_keys=["x"],
    )
    inputs = phlower_tensor_collection({"x": phlower_tensor(theta * 0.0)})

    x = solver.run(inputs, problem).unique_item().to_tensor()
    x.sum().backward()

    np.testing.assert_allclose(x.detach().numpy(), [1.5], rtol=1e-5)
    np.testing.assert_allclose(theta.grad.numpy(), [0.5], rtol=1e-3)


def test__solve_coefficients_matches_least_squares_for_full_rank():
    rng = np.random.default_rng(1)
    dG = torch.tensor(rng.normal(size=(8, 3)), dtype=torch.float64)
    g = torch.tensor(rng.normal(size=8), dtype=torch.float64)

    actual = anderson_module._solve_coefficients(dG, g, regularization=1e-12)

    desired = torch.linalg.lstsq(dG, g[:, None]).solution[:, 0]
    np.testing.assert_allclose(actual.numpy(), desired.numpy(), rtol=1e-8)


def test__solve_coefficients_ignores_zero_and_duplicate_columns():
    col = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64)
    dG = torch.stack(
        [col, torch.zeros(3, dtype=torch.float64), col.clone()], dim=1
    ).requires_grad_(True)
    g = torch.tensor([0.5, 1.0, 0.3], dtype=torch.float64, requires_grad=True)

    gamma = anderson_module._solve_coefficients(dG, g, regularization=1e-4)
    gamma.sum().backward()

    assert torch.isfinite(gamma).all()
    assert gamma[1] == 0.0
    # Duplicate columns share the weight symmetrically.
    np.testing.assert_allclose(gamma[0].item(), gamma[2].item(), rtol=2e-5)
    assert torch.isfinite(dG.grad).all()
    assert torch.isfinite(g.grad).all()


class TorchLinearResidualProblem(IOptimizeProblem):
    """R(x, b) = A x - b with a differentiable b."""

    def __init__(self, A: torch.Tensor, b: torch.Tensor) -> None:
        self._A = A
        self._b = b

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
            {"x": phlower_tensor(self._A @ x - self._b)}
        )


def test__gradient_is_finite_when_history_is_rank_deficient():
    # An unreachable threshold keeps iterating after convergence, so the
    # history holds more differences than unknowns (rank-deficient dG)
    # with nearly vanishing residual differences.
    A = torch.tensor([[3.0, 2.0], [2.0, 4.0]])
    b = torch.tensor([[2.0], [5.0]], requires_grad=True)
    problem = TorchLinearResidualProblem(A=A, b=b)
    solver = AndersonAccelerationSolver(
        max_iterations=5,
        convergence_threshold=0.0,
        divergence_threshold=1e6,
        update_keys=["x"],
        memory_length=10,
    )
    inputs = phlower_tensor_collection(
        {"x": phlower_tensor(torch.tensor([[5.0], [1.0]]))}
    )

    x = solver.run(inputs, problem).unique_item().to_tensor()
    x.sum().backward()

    assert solver.get_n_iterated() == 5
    assert not solver.get_converged()
    desired = torch.linalg.solve(A, b.detach())
    np.testing.assert_allclose(x.detach().numpy(), desired.numpy(), atol=1e-4)
    assert torch.isfinite(b.grad).all()
    # x* = A^{-1} b, so d(sum x*)/db = A^{-T} 1.
    desired_grad = torch.linalg.solve(A.T, torch.ones(2, 1))
    np.testing.assert_allclose(b.grad.numpy(), desired_grad.numpy(), atol=1e-2)


def test__raise_floating_point_error_for_nonfinite_residual():
    theta = torch.tensor([float("nan")])
    problem = AffineResidualProblem(a=2.0, theta=theta)
    solver = AndersonAccelerationSolver(
        max_iterations=10,
        convergence_threshold=1e-5,
        divergence_threshold=1e6,
        update_keys=["x"],
    )
    inputs = phlower_tensor_collection({"x": phlower_tensor([0.0])})

    with pytest.raises(FloatingPointError, match="Anderson"):
        solver.run(inputs, problem)


@pytest.mark.parametrize("exit_before_update_when_diverged", [True, False])
def test__exit_before_update_when_diverged(
    exit_before_update_when_diverged: bool,
):
    problem = AffineResidualProblem(a=2.0, theta=torch.tensor([1000.0]))
    solver = AndersonAccelerationSolver(
        max_iterations=10,
        convergence_threshold=1e-5,
        divergence_threshold=10.0,
        update_keys=["x"],
        exit_before_update_when_diverged=exit_before_update_when_diverged,
    )
    inputs = phlower_tensor_collection({"x": phlower_tensor([0.0])})

    actual = solver.run(inputs, problem).unique_item().to_tensor()

    assert solver.get_n_iterated() == 1
    assert not solver.get_converged()
    expected = 0.0 if exit_before_update_when_diverged else 1000.0
    np.testing.assert_allclose(actual.numpy(), [expected])


def test__initialize_from_setting():
    setting = AndersonAccelerationSolverSetting(
        convergence_threshold=0.01,
        max_iterations=100,
        divergence_threshold=100,
        memory_length=5,
        mixing=0.5,
        regularization=1e-3,
        update_keys=["a", "b"],
        operator_keys=["ga", "gb"],
        exit_before_update_when_diverged=True,
    )

    solver = AndersonAccelerationSolver.from_setting(setting)

    assert solver._keys == ["a", "b"]
    assert solver._operator_keys == ["ga", "gb"]
    assert solver.convergence_threshold == 0.01
    assert solver.max_iterations == 100
    assert solver.divergence_threshold == 100
    assert solver._memory_length == 5
    assert solver._mixing == 0.5
    assert solver._regularization == 1e-3
    assert solver._exit_before_update_when_diverged


def test__registered_as_anderson():
    assert get_iteration_solver("anderson") is AndersonAccelerationSolver


@pytest.mark.parametrize(
    "kwargs",
    [
        {"memory_length": 0},
        {"mixing": 0.0},
        {"regularization": 0.0},
        {"convergence_threshold": 10.0, "divergence_threshold": 1.0},
        {"unknown_field": 1},
    ],
)
def test__raise_error_for_invalid_setting(kwargs: dict):
    with pytest.raises(pydantic.ValidationError):
        AndersonAccelerationSolverSetting(update_keys=["x"], **kwargs)


def test__raise_error_when_empty_update_keys():
    with pytest.raises(pydantic.ValidationError, match="Set at least one"):
        AndersonAccelerationSolverSetting(update_keys=[])
