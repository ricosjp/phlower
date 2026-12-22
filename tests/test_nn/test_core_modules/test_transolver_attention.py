from unittest.mock import patch

import einops
import hypothesis.strategies as st
import numpy as np
import pytest
import torch
from hypothesis import given
from phlower_tensor import (
    PhlowerTensor,
    SimulationField,
    phlower_dimension_tensor,
    phlower_tensor,
)
from phlower_tensor.collections import phlower_tensor_collection
from phlower_tensor.functionals import to_batch

from phlower.nn import TransolverAttention
from phlower.settings._module_settings import TransolverAttentionSetting


def test__can_call_parameters():
    model = TransolverAttention(nodes=[16, 16, 16], heads=8)

    # To check TransolverAttention inherit torch.nn.Module appropriately
    _ = model.parameters()


@given(
    nodes_factor=st.lists(
        st.integers(min_value=1, max_value=10), min_size=3, max_size=3
    ),
    heads=st.integers(min_value=1, max_value=16),
    slice_num=st.integers(min_value=1, max_value=32),
    dropout=st.floats(min_value=0.0, max_value=1.0, exclude_max=True),
)
def test__can_pass_parameters_via_setting(
    nodes_factor: list[int],
    heads: int,
    slice_num: int,
    dropout: float,
):
    nodes = [x * heads for x in nodes_factor]
    setting = TransolverAttentionSetting(
        nodes=nodes,
        heads=heads,
        slice_num=slice_num,
        dropout=dropout,
    )
    model = TransolverAttention.from_setting(setting)

    assert model._nodes == nodes
    assert model._heads == heads
    assert model._slice_num == slice_num
    assert model._dropout_rate == dropout


def test__learnable_temperature_by_default():
    model = TransolverAttention(nodes=[16, 16, 16], heads=8)

    assert isinstance(model._temperature, torch.nn.Parameter)
    assert model._temperature.shape == (1, 8, 1, 1)
    assert torch.all(model._temperature == 0.5)


@pytest.mark.parametrize(
    "temperature, desired",
    [(None, (16 // 8) ** 0.5), (0.5, 0.5), (2.0, 2.0)],
)
def test__fixed_temperature(temperature: float | None, desired: float):
    model = TransolverAttention(
        nodes=[16, 16, 16],
        heads=8,
        learnable_temperature=False,
        temperature=temperature,
    )

    assert not isinstance(model._temperature, torch.nn.Parameter)
    assert model._temperature == pytest.approx(desired)


def test__raise_error_when_temperature_set_with_learnable():
    with pytest.raises(ValueError):
        _ = TransolverAttention(
            nodes=[16, 16, 16],
            heads=8,
            learnable_temperature=True,
            temperature=0.5,
        )


def test__applies_configured_linear_initializer():
    setting = TransolverAttentionSetting(
        nodes=[16, 16, 16],
        heads=8,
        linear_init={"init_parameters": {"std": 0.03}},
    )
    # Record the calls to trunc_normal_, which still initializes the weights
    with patch(
        "torch.nn.init.trunc_normal_", wraps=torch.nn.init.trunc_normal_
    ) as initialize:
        model = TransolverAttention.from_setting(setting)

    # Tensors are identified by object (id)
    actual = {
        id(call.args[0]): call.kwargs["std"]
        for call in initialize.call_args_list
    }
    layers = [
        layer for layer in model.modules() if isinstance(layer, torch.nn.Linear)
    ]
    assert actual == {id(layer.weight): 0.03 for layer in layers}


@pytest.mark.parametrize("learnable_temperature", [True, False])
def test__forward_with_temperature_options(learnable_temperature: bool):
    model = TransolverAttention(
        nodes=[8, 16, 8],
        heads=8,
        learnable_temperature=learnable_temperature,
    )
    _tensor = phlower_tensor(np.random.rand(10, 8), dtype=torch.float32)

    result = model.forward(phlower_tensor_collection({"input": _tensor}))

    assert result.shape == (10, 8)


@pytest.mark.parametrize(
    "nodes, heads, slice_num, dropout",
    [
        ([-1, 32, 5], 8, 32, 0.5),
        ([-1, 16, 20], 8, 8, 0.0),
    ],
)
@pytest.mark.parametrize(
    "input_shape, is_time_series",
    [
        ((10, 3, 1), False),
        ((20, 8), False),
        ((5, 20, 2, 1), False),
        ((2, 10, 3, 1), True),
        ((2, 10, 3, 5, 2, 16), True),
        ((1, 20, 6), True),
        ((5, 100, 5), True),
    ],
)
@pytest.mark.parametrize(
    "dimension", [{"Theta": 1}, {"M": 1, "T": -1}, None, {}]
)
def test__transolver_attention_for_vertexwise_tensor(
    nodes: list[int],
    heads: int,
    slice_num: int,
    dropout: float,
    input_shape: tuple[int],
    is_time_series: bool,
    dimension: dict | None,
):
    nodes[0] = input_shape[-1]
    _tensor = phlower_tensor(
        np.random.rand(*input_shape),
        is_time_series=is_time_series,
        dimension=dimension,
        dtype=torch.float32,
    )

    model = TransolverAttention(
        nodes=nodes,
        heads=heads,
        slice_num=slice_num,
        dropout=dropout,
    )

    result = model.forward(phlower_tensor_collection({"input": _tensor}))

    assert result.shape[:-1] == input_shape[:-1]
    assert result.shape[-1] == nodes[-1]
    if dimension is not None:
        assert (
            result.dimension.to_dict()
            == phlower_dimension_tensor(dimension).to_dict()
        )
    else:
        assert result.dimension is None


@pytest.mark.parametrize(
    "nodes, heads, slice_num, dropout",
    [
        ([-1, 32, 5], 8, 32, 0.5),
        ([-1, 16, 20], 8, 8, 0.0),
    ],
)
@pytest.mark.parametrize(
    "input_shapes, desired_shape",
    [([(10, 3, 8), (20, 3, 8)], (30, 3, -1))],
)
def test__transolver_attention_for_batched_tensor(
    nodes: list[int],
    heads: int,
    slice_num: int,
    dropout: float,
    input_shapes: list[tuple[int]],
    desired_shape: tuple[int],
):
    nodes[0] = input_shapes[0][-1]

    _tensors: list[PhlowerTensor] = [
        phlower_tensor(np.random.rand(*shape), dtype=torch.float32)
        for shape in input_shapes
    ]
    _tensor, batch_info = to_batch(_tensors)
    field = SimulationField({}, {"sample": batch_info})

    model = TransolverAttention(
        nodes=nodes,
        heads=heads,
        slice_num=slice_num,
        dropout=dropout,
        unbatch_key="sample",
    )

    result = model.forward(
        phlower_tensor_collection({"input": _tensor}), field_data=field
    )

    assert result.shape[:-1] == desired_shape[:-1]
    assert result.shape[-1] == nodes[-1]


def _original_transolver_attention(
    model: TransolverAttention, x: torch.Tensor
) -> torch.Tensor:
    """Physics-Attention of Transolver, with the projections on the points."""
    heads = model._heads
    k_x = einops.rearrange(model._to_k_x(x), "n (h f) -> h n f", h=heads)
    v_x = einops.rearrange(model._to_v_x(x), "n (h f) -> h n f", h=heads)
    temperature = model._temperature
    if model._learnable_temperature:
        temperature = torch.clamp(temperature[0], min=0.1)
    weights = torch.softmax(model._to_slice_weights(k_x) / temperature, -1)
    tokens = weights.transpose(-2, -1) @ v_x
    tokens = tokens / (weights.sum(-2).unsqueeze(-1) + 1e-5)
    tokens = torch.nn.functional.scaled_dot_product_attention(
        model._to_q_s(tokens), model._to_k_s(tokens), model._to_v_s(tokens)
    )
    out = einops.rearrange(weights @ tokens, "h n f -> n (h f)")
    return model._to_out(out)


@pytest.mark.parametrize(
    "nodes, heads, slice_num", [([8, 16, 8], 4, 6), ([5, 12, 3], 3, 10)]
)
@pytest.mark.parametrize("learnable_temperature", [True, False])
def test__same_result_as_original_formulation(
    nodes: list[int], heads: int, slice_num: int, learnable_temperature: bool
):
    model = TransolverAttention(
        nodes=nodes,
        heads=heads,
        slice_num=slice_num,
        learnable_temperature=learnable_temperature,
    ).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_()
    x = torch.rand(40, nodes[0], dtype=torch.float64, requires_grad=True)

    actual = model.forward(
        phlower_tensor_collection({"input": phlower_tensor(x)})
    ).to_tensor()
    actual_grads = torch.autograd.grad(actual.sum(), [x, *model.parameters()])
    desired = _original_transolver_attention(model, x)
    desired_grads = torch.autograd.grad(desired.sum(), [x, *model.parameters()])

    torch.testing.assert_close(actual, desired)
    for actual_grad, desired_grad in zip(
        actual_grads, desired_grads, strict=True
    ):
        torch.testing.assert_close(actual_grad, desired_grad)


def test__float64():
    model = TransolverAttention(nodes=[8, 16, 8], heads=4).double()
    x = torch.rand(50, 8, dtype=torch.float64)

    actual = model.forward(
        phlower_tensor_collection({"input": phlower_tensor(x)})
    )

    assert actual.dtype == torch.float64


def test__output_in_autocast_dtype():
    model = TransolverAttention(nodes=[8, 16, 8], heads=4)
    x = torch.rand(50, 8)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model.forward(
            phlower_tensor_collection({"input": phlower_tensor(x)})
        )

    assert actual.dtype == torch.bfloat16


def test__no_dropout_in_eval_mode():
    model = TransolverAttention(nodes=[8, 16, 8], heads=4, dropout=0.5)
    model.eval()
    inputs = phlower_tensor_collection(
        {"input": phlower_tensor(torch.rand(50, 8))}
    )

    np.testing.assert_array_equal(
        model.forward(inputs).numpy(), model.forward(inputs).numpy()
    )


def test__slice_logits_in_float32_under_autocast():
    model = TransolverAttention(nodes=[8, 16, 8], heads=4, slice_num=6)
    x = torch.rand(1, 50, 8).bfloat16()

    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model._slice_logits(x)

    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, model._slice_logits(x.float()))
