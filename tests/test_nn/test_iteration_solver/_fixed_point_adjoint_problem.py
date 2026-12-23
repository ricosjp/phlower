"""Common problem for the adjoint gradient tests of the nonlinear
fixed-point solvers (BB, Broyden, Anderson acceleration, Newton)."""

from __future__ import annotations

import gc

import torch
from phlower_tensor import phlower_tensor
from phlower_tensor.collections import (
    IPhlowerTensorCollections,
    phlower_tensor_collection,
)

from phlower.nn._group_module import _GroupOptimizeProblem
from phlower.nn._interface_iteration_solver import (
    IFIterationSolver,
    IOptimizeProblem,
)

DT = 0.1
N = 3
KEYS = ["u", "v"]
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Size of the problem for the memory tests. With N = 3 the unrolled graph
# is far smaller than the memory already allocated, so no difference
# between the adjoint and the unrolled backward shows up.
MEMORY_TEST_N = 20000
# The residual norm is absolute, so it grows with sqrt(MEMORY_TEST_N).
MEMORY_TEST_CONVERGENCE_THRESHOLD = 1.0e-10


def make_parameters(requires_grad: bool = True) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device=DEVICE).manual_seed(0)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(
            *shape, generator=generator, dtype=torch.float64, device=DEVICE
        ).requires_grad_(requires_grad)

    return {
        "A": rand(N, N),
        "B": rand(N, N),
        "c": rand(1),
        "f": rand(N, 1),
        "u0": rand(N, 1),
        "v0": rand(N, 1),
    }


def make_initials(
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


def make_problem(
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
                "u": phlower_tensor(u + DT * du),
                "v": phlower_tensor(v + DT * dv),
            }
        )

    return _GroupOptimizeProblem(
        initials=initials, step_forward=step_forward, steady_mode=False
    )


def loss(result: IPhlowerTensorCollections) -> torch.Tensor:
    u = result["u"].to_tensor()
    v = result["v"].to_tensor()
    n = u.shape[0]
    weight = torch.arange(1, n + 1, dtype=u.dtype, device=DEVICE).reshape(n, 1)
    return (u * weight).sum() + (v * v).sum()


def solve_and_differentiate(
    solver: IFIterationSolver,
) -> tuple[IPhlowerTensorCollections, dict[str, torch.Tensor]]:
    params = make_parameters()
    initials = make_initials(params)
    problem = make_problem(params, initials)

    result = solver.run(initials, problem)
    assert solver.get_converged()

    grads = torch.autograd.grad(loss(result), list(params.values()))
    return result, dict(zip(params.keys(), grads, strict=True))


def adjoint_gradients(
    solver: IFIterationSolver, loss_scale: float = 1.0
) -> dict[str, torch.Tensor]:
    params = make_parameters()
    initials = make_initials(params)
    problem = make_problem(params, initials)

    result = solver.run(initials, problem)
    assert solver.get_converged()

    scaled_loss = loss(result) * loss_scale
    grads = torch.autograd.grad(scaled_loss, list(params.values()))
    return dict(zip(params.keys(), grads, strict=True))


def reference_gradients(solver: IFIterationSolver) -> dict[str, torch.Tensor]:
    """Implicit gradient from the dense Jacobian at the converged point."""
    params = make_parameters()
    initials = make_initials(params)
    problem = make_problem(params, initials)
    with torch.no_grad():
        result = solver.run(initials, problem)

    x_star = {k: result[k].to_tensor().detach() for k in KEYS}
    sizes = [x_star[k].numel() for k in KEYS]

    def residual(packed: torch.Tensor) -> torch.Tensor:
        x = {
            k: t.reshape(x_star[k].shape)
            for k, t in zip(KEYS, packed.split(sizes), strict=True)
        }
        R = problem.gradient(
            initials | phlower_tensor_collection(x), update_keys=KEYS
        )
        return torch.cat([R[k].to_tensor().reshape(-1) for k in KEYS])

    packed = torch.cat([x_star[k].reshape(-1) for k in KEYS])
    jacobian = torch.autograd.functional.jacobian(residual, packed)

    packed_leaf = packed.clone().requires_grad_(True)
    x_leaf = {
        k: t.reshape(x_star[k].shape)
        for k, t in zip(KEYS, packed_leaf.split(sizes), strict=True)
    }
    (dloss_dx,) = torch.autograd.grad(
        loss(phlower_tensor_collection(x_leaf)), packed_leaf
    )
    adjoint = torch.linalg.solve(jacobian.T, dloss_dx)

    grads = torch.autograd.grad(
        residual(packed), list(params.values()), grad_outputs=-adjoint
    )
    return dict(zip(params.keys(), grads, strict=True))


def make_memory_test_parameters() -> dict[str, torch.Tensor]:
    """Parameters of the large banded problem for the memory tests.

    Every parameter has O(N) elements so that the memory shared by the
    adjoint and the unrolled backward stays small next to the unrolled
    graph, whose size grows with the number of iterations.
    """
    generator = torch.Generator(device=DEVICE).manual_seed(0)

    def rand(scale: float) -> torch.Tensor:
        return (
            scale
            * torch.rand(
                MEMORY_TEST_N,
                1,
                generator=generator,
                dtype=torch.float64,
                device=DEVICE,
            )
        ).requires_grad_(True)

    return {
        "a": rand(0.5),
        "b": rand(0.25),
        "c": rand(0.5),
        "d": rand(0.5),
        "f": rand(1.0),
        "u0": rand(1.0),
        "v0": rand(1.0),
    }


def make_memory_test_problem(
    params: dict[str, torch.Tensor], initials: IPhlowerTensorCollections
) -> _GroupOptimizeProblem:
    # Implicit Euler step of a coupled nonlinear system whose linear part
    # is tridiagonal (periodic), written with shifts instead of a matrix.
    def step_forward(
        h: IPhlowerTensorCollections,
    ) -> IPhlowerTensorCollections:
        u = h["u"].to_tensor()
        v = h["v"].to_tensor()
        f = h["f"].to_tensor()
        neighbors = torch.roll(u, 1, dims=0) + torch.roll(u, -1, dims=0)
        du = (
            torch.tanh(
                params["a"] * u + params["b"] * neighbors + params["c"] * v
            )
            + f
        )
        dv = torch.sin(params["d"] * v) - 0.5 * u * u
        return phlower_tensor_collection(
            {
                "u": phlower_tensor(u + DT * du),
                "v": phlower_tensor(v + DT * dv),
            }
        )

    return _GroupOptimizeProblem(
        initials=initials, step_forward=step_forward, steady_mode=False
    )


def solve_and_differentiate_memory_test(
    solver: IFIterationSolver,
) -> tuple[IPhlowerTensorCollections, dict[str, torch.Tensor]]:
    params = make_memory_test_parameters()
    initials = make_initials(params)
    problem = make_memory_test_problem(params, initials)

    result = solver.run(initials, problem)
    assert solver.get_converged()

    grads = torch.autograd.grad(loss(result), list(params.values()))
    return result, dict(zip(params.keys(), grads, strict=True))


def clear_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


class ScalarAffineProblem(IOptimizeProblem):
    """``R(x, theta) = a*x - theta`` with a single element."""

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


def run_scalar_affine(
    solver: IFIterationSolver, a: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve ``a*x = theta`` for x with update_keys ["x"]."""
    theta = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    problem = ScalarAffineProblem(a=a, theta=theta)
    initial = phlower_tensor_collection(
        {"x": phlower_tensor(torch.zeros(1, dtype=torch.float64))}
    )
    result = solver.run(initial, problem)["x"].to_tensor()
    assert solver.get_converged()
    return result, theta
