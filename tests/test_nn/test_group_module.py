import pathlib
import weakref
from unittest import mock

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from phlower_tensor import (
    SimulationField,
    phlower_array,
    phlower_tensor,
)
from phlower_tensor.collections import (
    IPhlowerTensorCollections,
    phlower_tensor_collection,
)

from phlower.nn import PhlowerGroupModule
from phlower.nn._group_module import _GroupOptimizeProblem
from phlower.settings import PhlowerSetting
from phlower.settings._group_setting import GroupModuleSetting
from phlower.utils import create_simulation_field
from tests.test_nn._module_reference import coordinate_angles, sine_cosine

_SAMPLE_SETTING_DIR = pathlib.Path(__file__).parent / "data/group"


def test__position_encodings_from_yaml() -> None:
    setting = PhlowerSetting.read_yaml(
        _SAMPLE_SETTING_DIR / "position_encoding.yml"
    )
    setting.model.network.resolve(is_first=True)
    model = PhlowerGroupModule.from_setting(setting.model.network)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.0, -3.0, 4.0]], requires_grad=True
    )

    output = model(
        phlower_tensor_collection({"positions": phlower_tensor(positions)}),
        field_data=None,
    )

    values = positions.detach().numpy().astype(np.float64)
    assert output["features"].dtype == torch.float64
    assert output["phases"].dtype == torch.float32
    np.testing.assert_allclose(
        output["features"].to_numpy(),
        sine_cosine(values, 8, 100),
        atol=1e-6,
        rtol=1e-6,
    )
    expected_phases = np.pad(
        coordinate_angles(values, 4, 100).reshape(2, 3), ((0, 0), (0, 1))
    )
    np.testing.assert_allclose(
        output["phases"].to_numpy(), expected_phases, atol=1e-6, rtol=1e-6
    )
    sum(
        value.to_tensor().square().sum() for value in output.values()
    ).backward()
    assert positions.grad is not None
    assert torch.isfinite(positions.grad).all()


@pytest.mark.parametrize("yaml_file", ["with_share_nn.yml"])
def test__resolve_modules_from_setting(yaml_file: str):
    setting_file = _SAMPLE_SETTING_DIR / yaml_file
    setting = PhlowerSetting.read_yaml(setting_file)

    setting.model.network.resolve(is_first=True)
    _ = PhlowerGroupModule.from_setting(setting.model.network)


@pytest.mark.parametrize(
    "yaml_file, coeff", [("forward_test.yml", 1.0), ("coeff_test.yml", -1.0)]
)
def test__can_load_coeff_for_module(
    yaml_file: str,
    coeff: float,
):
    setting_file = _SAMPLE_SETTING_DIR / yaml_file
    setting = PhlowerSetting.read_yaml(setting_file)

    setting.model.network.resolve(is_first=True)
    adapter = PhlowerGroupModule.from_setting(setting.model.network)

    input_tensor = phlower_tensor(torch.rand(2, 3))
    phlower_tensors = phlower_tensor_collection({"sample_input": input_tensor})

    actual = adapter.forward(phlower_tensors, field_data=None)
    np.testing.assert_almost_equal(
        actual["sample_output"].to_numpy(), coeff * input_tensor.to_numpy()
    )


@pytest.mark.parametrize("yaml_file", ["with_share_nn.yml"])
def test__draw(yaml_file: str):
    output_directory = pathlib.Path(__file__).parent / "out"

    setting_file = _SAMPLE_SETTING_DIR / yaml_file
    setting = PhlowerSetting.read_yaml(setting_file)

    setting.model.network.resolve(is_first=True)
    group = PhlowerGroupModule.from_setting(setting.model.network)

    group.draw(output_directory)


@pytest.mark.parametrize(
    "yaml_file, input_n_feature, n_nodes", [("with_share_nn.yml", 10, 20)]
)
def test__forward_and_backward(
    yaml_file: str, input_n_feature: int, n_nodes: int
):
    setting_file = _SAMPLE_SETTING_DIR / yaml_file
    setting = PhlowerSetting.read_yaml(setting_file)

    setting.model.network.resolve(is_first=True)
    group = PhlowerGroupModule.from_setting(setting.model.network)

    phlower_tensors = phlower_tensor_collection(
        {
            "feature0": phlower_array(
                np.random.rand(n_nodes, input_n_feature).astype(np.float32)
            ).to_tensor(),
            "feature1": phlower_array(
                np.random.rand(n_nodes, input_n_feature).astype(np.float32)
            ).to_tensor(),
        }
    )

    rng = np.random.default_rng()
    sparse_adj = phlower_array(
        sp.random(
            n_nodes, n_nodes, density=0.1, random_state=rng, dtype=np.float32
        )
    )
    nodal_nadj = phlower_tensor(sparse_adj.to_tensor())
    field_data = SimulationField(field_tensors={"support1": nodal_nadj})

    output = group.forward(data=phlower_tensors, field_data=field_data)

    actual = output.unique_item()
    dummy_label = torch.rand(*actual.shape)
    loss = torch.nn.functional.mse_loss(actual, dummy_label)

    loss.backward()


@pytest.mark.parametrize("yaml_file, n_nodes", [("meshgraphnet.yml", 20)])
def test__forward_and_backward_meshgraphnet_blocks(
    yaml_file: str, n_nodes: int
):
    setting_file = _SAMPLE_SETTING_DIR / yaml_file
    setting = PhlowerSetting.read_yaml(setting_file)

    setting.model.network.resolve(is_first=True)
    group = PhlowerGroupModule.from_setting(setting.model.network)

    phlower_tensors = phlower_tensor_collection(
        {"point": phlower_tensor(torch.rand(n_nodes, 3))}
    )

    adjacency = np.triu(np.random.rand(n_nodes, n_nodes) > 0.5, k=1)
    adjacency = adjacency + adjacency.T + np.eye(n_nodes, dtype=bool)
    nodal_nadj = phlower_tensor(
        torch.from_numpy(adjacency.astype(np.float32)).to_sparse()
    )
    field_data = SimulationField(field_tensors={"support1": nodal_nadj})

    output = group.forward(data=phlower_tensors, field_data=field_data)

    actual = output.unique_item()
    assert actual.shape == (n_nodes, 2)

    dummy_label = torch.rand(*actual.shape)
    loss = torch.nn.functional.mse_loss(actual, dummy_label)

    loss.backward()

    grads = [p.grad for p in group.parameters()]
    assert all(g is not None for g in grads)


@pytest.mark.parametrize(
    "yaml_file, time_series_length",
    [
        ("forward_time_series.yml", 3),
        ("forward_time_series_any.yml", 7),
        ("forward_time_series_any.yml", 1),
    ],
)
def test__forward_time_series_mode(yaml_file: str, time_series_length: int):
    setting_file = _SAMPLE_SETTING_DIR / yaml_file
    setting = PhlowerSetting.read_yaml(setting_file)

    setting.model.network.resolve(is_first=True)
    group = PhlowerGroupModule.from_setting(setting.model.network)

    input_tensor = phlower_tensor(torch.rand(10, 3))
    time_series_tensor = phlower_tensor(
        torch.rand(time_series_length, 10, 1), is_time_series=True
    )
    phlower_tensors = phlower_tensor_collection(
        {
            "sample_input": input_tensor,
            "time_series_boundary": time_series_tensor,
        }
    )

    results = group.forward(phlower_tensors, field_data=None)
    out = results.unique_item()
    assert out.is_time_series

    assert out.time_series_length == time_series_length


def test__forward_once_without_time_series_input():
    setting = PhlowerSetting.read_yaml(
        _SAMPLE_SETTING_DIR / "forward_time_series_any.yml"
    )
    setting.model.network.resolve(is_first=True)
    group = PhlowerGroupModule.from_setting(setting.model.network)

    input_tensor = phlower_tensor(torch.rand(10, 3))
    boundary = torch.rand(10, 1)
    actual = group.forward(
        phlower_tensor_collection(
            {
                "sample_input": input_tensor,
                "time_series_boundary": phlower_tensor(boundary),
            }
        ),
        field_data=None,
    ).unique_item()
    desired = group.forward(
        phlower_tensor_collection(
            {
                "sample_input": input_tensor,
                "time_series_boundary": phlower_tensor(
                    boundary[None], is_time_series=True
                ),
            }
        ),
        field_data=None,
    ).unique_item()

    # NOTE: The step without a time axis equals
    # the first step of a time series of length 1.
    assert not actual.is_time_series
    np.testing.assert_array_almost_equal(
        actual.numpy(), desired.numpy()[0], decimal=5
    )


@pytest.mark.parametrize("yaml_file", ["forward_time_series.yml"])
def test__calculation_graph_when_time_series_mode(yaml_file: str):
    setting_file = _SAMPLE_SETTING_DIR / yaml_file
    setting = PhlowerSetting.read_yaml(setting_file)

    setting.model.network.resolve(is_first=True)
    group = PhlowerGroupModule.from_setting(setting.model.network)

    input_tensor = phlower_tensor(torch.rand(2, 3))
    phlower_tensors = phlower_tensor_collection({"sample_input": input_tensor})

    results = group.forward(phlower_tensors, field_data=None)
    out = results.unique_item()
    assert out.is_time_series

    # Check time series tensors are not parent-child
    #  relashionship on calculation graph
    grads = torch.autograd.grad(
        [out[0].to_tensor()],
        [out[1].to_tensor()],
        grad_outputs=[torch.ones_like(out[0].to_tensor())],
        retain_graph=True,
        allow_unused=True,
    )
    assert grads[0] is None


@pytest.mark.parametrize(
    "input_time_series, time_series_length, expected",
    [
        ([5, 0, 0], 5, 5),
        ([0, 0, 0], 3, 3),
        ([6, 6, 0], -1, 6),
        ([0, 0, 0], -1, 1),
    ],
)
@mock.patch("phlower.nn._group_module.reduce_stack")
def test__forward_count_when_time_series_input(
    mock_reduce_stack: mock.MagicMock,
    input_time_series: list[int],
    time_series_length: int | None,
    expected: int,
):
    group = PhlowerGroupModule(
        name="test_group",
        modules=[],
        no_grad=False,
        inputs=[{"name": "input"}],
        destinations=["next_group"],
        output_keys=["output"],
        is_steady_problem=False,
        iteration_solver=None,
        time_series_length=time_series_length,
    )

    mock_input = phlower_tensor_collection(
        {
            f"input_{i}": phlower_tensor(
                torch.rand(t, 10, 1), is_time_series=True
            )
            if t > 0
            else phlower_tensor(torch.rand(10, 1))
            for i, t in enumerate(input_time_series)
        }
    )

    with mock.patch.object(PhlowerGroupModule, "_forward") as mocked:
        group.forward(mock_input, field_data=None)

        assert mocked.call_count == expected


def _create_group_with_inputs(
    time_series_length: int | None, input_time_series: list[int]
) -> tuple[PhlowerGroupModule, IPhlowerTensorCollections]:
    group = PhlowerGroupModule(
        name="test_group",
        modules=[],
        no_grad=False,
        inputs=[{"name": "input"}],
        destinations=["next_group"],
        output_keys=["output"],
        is_steady_problem=False,
        iteration_solver=None,
        time_series_length=time_series_length,
    )
    inputs = phlower_tensor_collection(
        {
            f"input_{i}": phlower_tensor(
                torch.rand(t, 10, 1), is_time_series=True
            )
            if t > 0
            else phlower_tensor(torch.rand(10, 1))
            for i, t in enumerate(input_time_series)
        }
    )
    return group, inputs


@pytest.mark.parametrize(
    "time_series_length, input_time_series, expected",
    [
        (None, [5, 0], False),
        (0, [5, 0], False),
        (3, [0, 0], True),
        (-1, [5, 0], True),
        (-1, [0, 0], False),
    ],
)
def test__do_time_series_iteration(
    time_series_length: int | None,
    input_time_series: list[int],
    expected: bool,
):
    group, inputs = _create_group_with_inputs(
        time_series_length, input_time_series
    )

    assert group.do_time_series_iteration(inputs) == expected


def test__raise_error_when_no_time_axis_to_iterate_over():
    group, inputs = _create_group_with_inputs(-1, [0, 0])

    with pytest.raises(ValueError, match="no time axis"):
        group._forward_time_series(inputs, field_data=None)


@pytest.mark.parametrize(
    "input_time_series, time_series_length",
    [([5, 0, 0], 5), ([0, 0, 0], 3), ([6, 6, 0], -1)],
)
@mock.patch("phlower.nn._group_module.reduce_stack")
def test__snapshot_input_when_time_series_forward(
    mock_reduce_stack: mock.MagicMock,
    input_time_series: list[int],
    time_series_length: int | None,
):
    group = PhlowerGroupModule(
        name="test_group",
        modules=[],
        no_grad=False,
        inputs=[{"name": "input"}],
        destinations=["next_group"],
        output_keys=["output"],
        is_steady_problem=False,
        iteration_solver=None,
        time_series_length=time_series_length,
    )

    mock_input = phlower_tensor_collection(
        {
            f"input_{i}": phlower_tensor(
                torch.rand(t, 10, 1), is_time_series=True
            )
            if t > 0
            else phlower_tensor(torch.rand(10, 1))
            for i, t in enumerate(input_time_series)
        }
    )

    with mock.patch.object(PhlowerGroupModule, "_forward") as mocked:
        group.forward(mock_input, field_data=None)

        for args in mocked.call_args_list:
            arg: IPhlowerTensorCollections = args.args[0]
            assert arg.get_time_series_length() == 0


@pytest.mark.parametrize(
    "dict_data_shapes",
    [
        {
            "a": (10, 4),
            "b": (10, 3, 4),
        }
    ],
)
@pytest.mark.parametrize(
    "target_keys",
    [
        ["a"],
        ["b"],
        ["a", "b"],
    ],
)
@pytest.mark.parametrize("steady_mode", [True, False])
def test__subtract_input_for_gradient(
    dict_data_shapes: dict[str, tuple[int]],
    target_keys: list[str],
    steady_mode: bool,
):
    initial = phlower_tensor_collection(
        {k: phlower_tensor(torch.rand(v)) for k, v in dict_data_shapes.items()}
    )
    input_ = phlower_tensor_collection(
        {k: phlower_tensor(torch.rand(v)) for k, v in dict_data_shapes.items()}
    )
    diff = phlower_tensor_collection(
        {k: phlower_tensor(torch.rand(v)) for k, v in dict_data_shapes.items()}
    )

    def step_forward_wo_input(
        input_: IPhlowerTensorCollections,
    ) -> IPhlowerTensorCollections:
        return diff

    def step_forward_w_input(
        input_: IPhlowerTensorCollections,
    ) -> IPhlowerTensorCollections:
        return input_ + diff

    problem_wo_subtract = _GroupOptimizeProblem(
        initials=initial,
        step_forward=step_forward_wo_input,
        steady_mode=steady_mode,
    )
    desired_gradient = problem_wo_subtract.gradient(
        input_, update_keys=target_keys, operator_keys=target_keys
    )

    problem_w_subtract = _GroupOptimizeProblem(
        initials=initial,
        step_forward=step_forward_w_input,
        steady_mode=steady_mode,
    )
    actual_gradient = problem_w_subtract.gradient(
        input_, update_keys=target_keys
    )

    for (actual_key, actual_value), (desired_key, desired_value) in zip(
        actual_gradient.items(), desired_gradient.items(), strict=True
    ):
        assert actual_key == desired_key
        np.testing.assert_almost_equal(
            actual_value.numpy(), desired_value.numpy()
        )


@pytest.mark.parametrize(
    "yaml_file", ["forward_time_series_with_promoted_field.yml"]
)
def test__field_data_is_overwritten(yaml_file: str):
    setting = PhlowerSetting.read_yaml(_SAMPLE_SETTING_DIR / yaml_file)
    setting.model.resolve()

    group = PhlowerGroupModule.from_setting(setting.model.network)

    support1_input = phlower_tensor(
        phlower_array(
            sp.random(10, 10, density=0.1, format="csr", dtype=np.float32)
        ).to_tensor()
    )
    support1_field = phlower_tensor(
        phlower_array(
            sp.random(10, 10, density=0.1, format="csr", dtype=np.float32)
        ).to_tensor()
    )

    with pytest.raises(AssertionError):
        np.testing.assert_array_almost_equal(
            support1_input.to_tensor().to_dense().numpy(),
            support1_field.to_tensor().to_dense().numpy(),
        )

    mock_input = phlower_tensor_collection(
        {
            "sample_input": phlower_tensor(torch.rand(10, 3)),
            "support1": support1_input,
        }
    )
    field_data = create_simulation_field(
        field_tensors={"support1": support1_field},
        batch_info={},
    )

    with mock.patch.object(PhlowerGroupModule, "_forward") as mocked:
        _ = group(mock_input, field_data=field_data)

        assert mocked.call_count == 1
        inputs, kwargs = mocked.call_args

        assert "support1" not in inputs

        used_field_data = kwargs["field_data"]
        assert "support1" in used_field_data
        np.testing.assert_array_almost_equal(
            used_field_data["support1"].to_tensor().to_dense().numpy(),
            support1_input.to_tensor().to_dense().numpy(),
        )

    np.testing.assert_array_almost_equal(
        field_data["support1"].to_tensor().to_dense().numpy(),
        support1_field.to_tensor().to_dense().numpy(),
    )


# @pytest.mark.parametrize()
def test__requires_grad_with_keys():
    setting = GroupModuleSetting(
        **{
            "name": "test_group",
            "modules": [
                {
                    "name": "test_module",
                    "nn_type": "Identity",
                    "input_keys": ["input"],
                    "output_key": "output",
                }
            ],
            "no_grad": False,
            "inputs": [{"name": "input", "requires_grad": True}],
            "outputs": [{"name": "output"}],
        }
    )
    group = PhlowerGroupModule.from_setting(setting)

    data = phlower_tensor_collection(
        {
            "input": phlower_tensor(torch.rand(10, 3)),
            "other": phlower_tensor(torch.rand(10, 3)),
        }
    )
    assert data["input"].to_tensor().requires_grad is False

    out = group(data, field_data=None)

    # requires_grad is in-place operation
    assert data["input"].to_tensor().requires_grad is True
    assert out["output"].to_tensor().requires_grad is True


def test__release_outputs_of_finished_modules_in_prediction():
    setting = PhlowerSetting.read_yaml(_SAMPLE_SETTING_DIR / "chain.yml")
    setting.model.network.resolve(is_first=True)
    group = PhlowerGroupModule.from_setting(setting.model.network)
    first_output: list[weakref.ref] = []
    alive_at_last: list[bool] = []

    def keep_reference(result: IPhlowerTensorCollections, **kwards) -> None:
        first_output.append(weakref.ref(result.unique_item().to_tensor()))

    def check_alive(**kwards) -> None:
        alive_at_last.append(first_output[0]() is not None)

    group.search_module(
        "MLP_1", return_adaptor=True
    ).register_phlower_forward_hook(keep_reference)
    group.search_module(
        "MLP_3", return_adaptor=True
    ).register_phlower_forward_hook(check_alive)

    with torch.no_grad():
        group.forward(
            phlower_tensor_collection(
                {"sample_input": phlower_tensor(torch.rand(10, 3))}
            ),
            field_data=None,
        )

    assert alive_at_last == [False]
