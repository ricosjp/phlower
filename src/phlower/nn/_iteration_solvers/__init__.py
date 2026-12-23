from phlower.nn._interface_iteration_solver import IFIterationSolver
from phlower.nn._iteration_solvers._anderson_acceleration import (
    AndersonAccelerationSolver,
)
from phlower.nn._iteration_solvers._barzilai_borwein_solver import (
    BarzilaiBorweinSolver,
)
from phlower.nn._iteration_solvers._bicgstab_solver import (
    BiCGStabSolver,
)
from phlower.nn._iteration_solvers._broyden_solver import BroydenSolver
from phlower.nn._iteration_solvers._conjugate_gradient_solver import (
    ConjugateGradientSolver,
)
from phlower.nn._iteration_solvers._empty_solver import EmptySolver
from phlower.nn._iteration_solvers._newton_solver import NewtonSolver
from phlower.nn._iteration_solvers._simple_iteration_solver import (
    SimpleIterationSolver,
)
from phlower.utils.enums import PhlowerIterationSolverType

_name2solver: dict[str, type[IFIterationSolver]] = {
    PhlowerIterationSolverType.none.name: EmptySolver,
    PhlowerIterationSolverType.simple.name: SimpleIterationSolver,
    PhlowerIterationSolverType.bb.name: BarzilaiBorweinSolver,
    PhlowerIterationSolverType.cg.name: ConjugateGradientSolver,
    PhlowerIterationSolverType.bicgstab.name: BiCGStabSolver,
    PhlowerIterationSolverType.broyden.name: BroydenSolver,
    PhlowerIterationSolverType.anderson.name: AndersonAccelerationSolver,
    PhlowerIterationSolverType.newton.name: NewtonSolver,
}


def get_iteration_solver(name: str) -> type[IFIterationSolver]:
    if name not in _name2solver:
        raise NotImplementedError(
            f"Iteration solver named {name} is not implemented."
        )
    return _name2solver[name]
