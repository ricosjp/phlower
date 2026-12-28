"""Tests for the iteration solvers under bfloat16 autocast."""

from __future__ import annotations

import pytest
import torch
from phlower_tensor import SimulationField, phlower_tensor
from phlower_tensor.collections import phlower_tensor_collection

from phlower.nn import PhlowerGroupModule
from phlower.settings._group_setting import GroupModuleSetting

# The thresholds are never reached in two iterations, so that every solver
# goes through its handling of non-convergence.
_PARAMETERS = {
    "max_iterations": 2,
    "convergence_threshold": 1.0e-30,
    "divergence_threshold": 1.0e30,
    "update_keys": ["x"],
    "operator_keys": ["x"],
}

_SOLVER_PARAMETERS = {
    "bb": _PARAMETERS,
    "broyden": _PARAMETERS,
    "anderson": _PARAMETERS,
    "newton": _PARAMETERS | {"linear_max_iterations": 2},
    "cg": _PARAMETERS,
    "bicgstab": _PARAMETERS,
}


def _group(solver_type: str, autocast: bool) -> PhlowerGroupModule:
    setting = GroupModuleSetting(
        name="group",
        inputs=[{"name": "x", "n_last_dim": 4}],
        outputs=[{"name": "x", "n_last_dim": 4}],
        modules=[
            {
                "nn_type": "MLP",
                "name": "mlp",
                "input_keys": ["x"],
                "output_key": "x",
                "nn_parameters": {"nodes": [4, 4], "activations": ["tanh"]},
            }
        ],
        solver_type=solver_type,
        solver_parameters=_SOLVER_PARAMETERS[solver_type],
        autocast=autocast,
    )
    return PhlowerGroupModule.from_setting(setting)


@pytest.mark.parametrize("solver_type", _SOLVER_PARAMETERS)
@pytest.mark.parametrize(
    "autocast, input_dtype, desired_dtype",
    [
        (True, torch.float32, torch.float32),
        (True, torch.bfloat16, torch.bfloat16),
        (False, torch.float32, torch.float32),
        (False, torch.bfloat16, torch.float32),
    ],
)
def test__output_dtype_of_unconverged_solver_under_autocast(
    solver_type: str,
    autocast: bool,
    input_dtype: torch.dtype,
    desired_dtype: torch.dtype,
):
    torch.manual_seed(0)
    group = _group(solver_type, autocast=autocast)
    inputs = phlower_tensor_collection(
        {"x": phlower_tensor(torch.rand(10, 4, dtype=input_dtype))}
    )

    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = group.forward(
            inputs, field_data=SimulationField(phlower_tensor_collection({}))
        )

    assert not group._iteration_solver.get_converged()
    assert actual["x"].dtype == desired_dtype
