import pydantic
import pytest
from hypothesis import given
from hypothesis import strategies as st

from phlower.nn._iteration_solvers._newton_solver import NewtonSolver
from phlower.settings import GroupModuleSetting
from phlower.settings._iteration_solver_setting import (
    BarzilaiBoweinSolverSetting,
    BroydenSolverSetting,
    ConjugateGradientSolverSetting,
    EmptySolverSetting,
    NewtonSolverSetting,
    SimpleSolverSetting,
)
from phlower.utils.enums import PhlowerIterationSolverType


def test__empty_setting():
    setting = EmptySolverSetting()
    assert len(setting.get_update_keys()) == 0


@given(solver_type=st.sampled_from(PhlowerIterationSolverType))
def test__all_iteration_solver_type_are_mapped(
    solver_type: PhlowerIterationSolverType,
):
    if solver_type == PhlowerIterationSolverType.none:
        solver_parameters = {}
    else:
        solver_parameters = {"update_keys": ["a"]}

    _ = GroupModuleSetting(
        name="test",
        solver_type=solver_type,
        solver_parameters=solver_parameters,
    )


# region test for Simple solver setting


@pytest.mark.parametrize(
    "convergence_threshold, max_iterations",
    [(-0.001, 100), (100, -123), (-100, -20)],
)
def test__raise_error_for_invalid_args_in_simple_setting(
    convergence_threshold: float, max_iterations: int
):
    with pytest.raises(pydantic.ValidationError) as ex:
        _ = SimpleSolverSetting(
            target_keys=["sample"],
            convergence_threshold=convergence_threshold,
            max_iterations=max_iterations,
        )

        assert "must be positive value" in str(ex)


def test__raise_error_when_empty_targets_in_simple_setting():
    with pytest.raises(pydantic.ValidationError) as ex:
        _ = SimpleSolverSetting(
            target_keys=[],
        )

        assert "Set at least one target item" in str(ex)


def test__simple_target_keys_is_deprecated_and_correctly_passed():
    setting = SimpleSolverSetting(
        target_keys=["a", "b", "c"],
        convergence_threshold=0.1,
        max_iterations=10,
    )

    assert setting.update_keys == ["a", "b", "c"]

    with pytest.deprecated_call():
        _ = setting.target_keys


def test__simple_raise_error_when_both_update_and_target_keys_are_set():
    with pytest.raises(
        ValueError, match="Cannot set both target_keys and update_keys"
    ):
        _ = SimpleSolverSetting(
            update_keys=["a", "b"],
            target_keys=["c", "d"],
        )


# endregion


# region test for Barazilai Borwein setting


@pytest.mark.parametrize(
    "convergence_threshold, divergence_threshold, max_iterations",
    [
        (10, -0.001, 100),
        (2, 100, -123),
        (3, -100, -20),
        (-0.210, 0.001, 100),
        (-3, 100, -20),
    ],
)
def test__raise_error_for_invalid_args_in_bb_setting(
    convergence_threshold: float,
    divergence_threshold: float,
    max_iterations: int,
):
    with pytest.raises(pydantic.ValidationError) as ex:
        _ = BarzilaiBoweinSolverSetting(
            target_keys=["sample"],
            convergence_threshold=convergence_threshold,
            divergence_threshold=divergence_threshold,
            max_iterations=max_iterations,
        )

        assert "must be positive value" in str(ex)


@pytest.mark.parametrize(
    "convergence_threshold, divergence_threshold",
    [(1000, 0.00001), (10000, 10000), (0.333, 0.222)],
)
def test__raise_error_when_convergence_is_greater_than_divergenve(
    convergence_threshold: float, divergence_threshold: float
):
    with pytest.raises(pydantic.ValidationError) as ex:
        _ = BarzilaiBoweinSolverSetting(
            target_keys=["sample"],
            convergence_threshold=convergence_threshold,
            divergence_threshold=divergence_threshold,
        )

        assert "convergence threshold must be less than d" in str(ex)


def test__raise_error_when_empty_targets_in_bb_setting():
    with pytest.raises(pydantic.ValidationError) as ex:
        _ = BarzilaiBoweinSolverSetting(
            target_keys=[],
        )

        assert "Set at least one target item" in str(ex)


@pytest.mark.parametrize("bb_type", ["long_short", "sample", "aaaa"])
def test__raise_error_when_invalid_bb_type(bb_type: str):
    with pytest.raises(pydantic.ValidationError):
        _ = BarzilaiBoweinSolverSetting(target_keys=["aaa"], bb_type=bb_type)


def test__target_keys_is_deprecated_and_correctly_passed():
    setting = BarzilaiBoweinSolverSetting(
        target_keys=["a", "b", "c"],
        convergence_threshold=0.1,
        max_iterations=10,
        divergence_threshold=50,
    )

    assert setting.update_keys == ["a", "b", "c"]
    assert setting.operator_keys == ["a", "b", "c"]

    with pytest.deprecated_call():
        _ = setting.target_keys


def test__update_and_residual_keys():
    setting = BarzilaiBoweinSolverSetting(
        update_keys=["a", "b"],
        operator_keys=["c", "d", "e"],
        convergence_threshold=0.1,
        max_iterations=10,
        divergence_threshold=50,
    )

    assert setting.update_keys == ["a", "b"]
    assert setting.operator_keys == ["c", "d", "e"]


def test__raise_error_when_both_update_and_target_keys_are_set():
    with pytest.raises(
        ValueError, match="Cannot set both target_keys and update_keys"
    ):
        _ = BarzilaiBoweinSolverSetting(
            update_keys=["a", "b"],
            target_keys=["c", "d"],
        )


def test__raise_error_when_both_operator_and_target_keys_are_set():
    with pytest.raises(
        ValueError, match="Cannot set both target_keys and operator_keys"
    ):
        _ = BarzilaiBoweinSolverSetting(
            operator_keys=["a", "b"],
            target_keys=["c", "d"],
        )


@pytest.mark.parametrize(
    "context, expected",
    [
        ({"version": "0.3.0"}, True),
        ({"version": "0.4.0.dev0"}, True),
        (
            {"version": "0.4.0.dev1"},
            False,
        ),  # higher than 0.4.0.dev1, the default value is False
        ({"version": "1.0.0"}, False),
        ({}, False),
    ],
)
def test__default_value_of_skip_last_update(
    context: dict[str, str], expected: bool
):
    # This test is for checking the default value
    # of skip_last_update for backward compatibility.
    content = {
        "update_keys": ["a", "b"],
        "convergence_threshold": 0.1,
        "max_iterations": 10,
        "divergence_threshold": 50,
    }
    setting = BarzilaiBoweinSolverSetting.model_validate(
        content, context=context
    )

    assert setting.skip_last_update is expected


# endregion


# region test for Broyden setting


@pytest.mark.parametrize(
    "convergence_threshold, divergence_threshold,"
    " max_iterations, memory_length",
    [
        (10, -0.001, 100, 10),
        (2, 100, -123, 10),
        (3, -100, -20, 10),
        (-0.210, 0.001, 100, 10),
        (-3, 100, -20, 10),
        (0.01, 100, 100, -1),
        (0.01, 100, 100, 0),
    ],
)
def test__raise_error_for_invalid_args_in_broyden_setting(
    convergence_threshold: float,
    divergence_threshold: float,
    max_iterations: int,
    memory_length: int,
):
    with pytest.raises(pydantic.ValidationError):
        _ = BroydenSolverSetting(
            update_keys=["sample"],
            convergence_threshold=convergence_threshold,
            divergence_threshold=divergence_threshold,
            max_iterations=max_iterations,
            memory_length=memory_length,
        )


@pytest.mark.parametrize(
    "convergence_threshold, divergence_threshold",
    [(1000, 0.00001), (10000, 10000), (0.333, 0.222)],
)
def test__raise_error_when_convergence_is_greater_than_divergence_in_broyden(
    convergence_threshold: float, divergence_threshold: float
):
    with pytest.raises(pydantic.ValidationError) as ex:
        _ = BroydenSolverSetting(
            update_keys=["sample"],
            convergence_threshold=convergence_threshold,
            divergence_threshold=divergence_threshold,
        )

    assert "convergence threshold must be less than d" in str(ex.value)


def test__raise_error_when_empty_targets_in_broyden_setting():
    with pytest.raises(pydantic.ValidationError) as ex:
        _ = BroydenSolverSetting(
            update_keys=[],
        )

    assert "Set at least one update item" in str(ex.value)


def test__raise_error_when_unknown_field_in_broyden_setting():
    with pytest.raises(pydantic.ValidationError):
        _ = BroydenSolverSetting(update_keys=["aaa"], bb_type="long")


@pytest.mark.parametrize("target_keys", [[], ["a"]])
def test__broyden_rejects_legacy_target_keys(target_keys: list[str]):
    with pytest.raises(pydantic.ValidationError) as exc_info:
        BroydenSolverSetting(update_keys=["a"], target_keys=target_keys)

    assert any(
        error["loc"] == ("target_keys",) and error["type"] == "extra_forbidden"
        for error in exc_info.value.errors()
    )


def test__broyden_update_and_residual_keys():
    setting = BroydenSolverSetting(
        update_keys=["a", "b"],
        operator_keys=["c", "d", "e"],
        convergence_threshold=0.1,
        max_iterations=10,
        divergence_threshold=50,
        memory_length=7,
    )

    assert setting.update_keys == ["a", "b"]
    assert setting.operator_keys == ["c", "d", "e"]
    assert setting.memory_length == 7
    assert "skip_last_update" not in setting.model_dump()


@pytest.mark.parametrize("skip_last_update", [False, True])
def test__broyden_rejects_legacy_skip_last_update(skip_last_update: bool):
    with pytest.raises(pydantic.ValidationError) as exc_info:
        BroydenSolverSetting(
            update_keys=["a"], skip_last_update=skip_last_update
        )

    assert any(
        error["loc"] == ("skip_last_update",)
        and error["type"] == "extra_forbidden"
        for error in exc_info.value.errors()
    )


# endregion


# region test for Newton setting


@pytest.mark.parametrize(
    "convergence_threshold, divergence_threshold,"
    " max_iterations, linear_max_iterations",
    [
        (10, -0.001, 100, 10),
        (2, 100, -123, 10),
        (-0.210, 0.001, 100, 10),
        (0.01, 100, 100, 1),
        (0.01, 100, 100, 0),
    ],
)
def test__raise_error_for_invalid_args_in_newton_setting(
    convergence_threshold: float,
    divergence_threshold: float,
    max_iterations: int,
    linear_max_iterations: int,
):
    with pytest.raises(pydantic.ValidationError):
        _ = NewtonSolverSetting(
            update_keys=["sample"],
            convergence_threshold=convergence_threshold,
            divergence_threshold=divergence_threshold,
            max_iterations=max_iterations,
            linear_max_iterations=linear_max_iterations,
        )


@pytest.mark.parametrize(
    "convergence_threshold, divergence_threshold",
    [(1000, 0.00001), (10000, 10000), (0.333, 0.222)],
)
def test__raise_error_when_convergence_is_greater_than_divergence_in_newton(
    convergence_threshold: float, divergence_threshold: float
):
    with pytest.raises(pydantic.ValidationError) as ex:
        _ = NewtonSolverSetting(
            update_keys=["sample"],
            convergence_threshold=convergence_threshold,
            divergence_threshold=divergence_threshold,
        )

    assert "convergence threshold must be less than d" in str(ex.value)


def test__raise_error_when_empty_targets_in_newton_setting():
    with pytest.raises(pydantic.ValidationError) as ex:
        _ = NewtonSolverSetting(update_keys=[])

    assert "Set at least one update item" in str(ex.value)


def test__raise_error_when_unknown_field_in_newton_setting():
    with pytest.raises(pydantic.ValidationError):
        _ = NewtonSolverSetting(update_keys=["aaa"], memory_length=10)


def test__newton_setting_creates_solver():
    setting = NewtonSolverSetting(
        update_keys=["a", "b"],
        operator_keys=["c", "d"],
        convergence_threshold=0.1,
        max_iterations=10,
        divergence_threshold=50,
        linear_max_iterations=20,
        linear_convergence_threshold=1e-6,
        exact_backward_flag=False,
    )
    solver = NewtonSolver.from_setting(setting)

    assert solver.max_iterations == 10
    assert solver.convergence_threshold == 0.1
    assert solver._keys == ["a", "b"]
    assert solver._operator_keys == ["c", "d"]
    assert solver._linear_solver._max_iterations == 20
    assert solver._linear_solver._convergence_threshold == 1e-6
    assert solver._fixed_point_adjoint_solver is not None


# endregion


# region test for conjugate gradient setting


def test__cg_empty_list_is_not_allowed():
    with pytest.raises(pydantic.ValidationError, match="update_keys"):
        ConjugateGradientSolverSetting(update_keys=[])


def test__cg_convergence_must_be_less_than_divergence():
    with pytest.raises(
        pydantic.ValidationError,
        match="convergence threshold must be",
    ):
        ConjugateGradientSolverSetting(
            update_keys=["a"],
            convergence_threshold=0.1,
            divergence_threshold=0.01,
        )


# endregion
