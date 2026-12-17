import pydantic
import pytest
import torch
from phlower_tensor import phlower_tensor
from phlower_tensor.collections import (
    IPhlowerTensorCollections,
    phlower_tensor_collection,
)

from phlower.services.utils import ForwardAutocast
from phlower.settings import PhlowerPredictorSetting, PhlowerTrainerSetting


def _linear_forward(
    linear: torch.nn.Linear, x: torch.Tensor, dtypes: list[torch.dtype]
) -> IPhlowerTensorCollections:
    y = linear(x)
    dtypes.append(y.dtype)
    return phlower_tensor_collection(
        {"y": phlower_tensor(y), "index": phlower_tensor(torch.arange(3))}
    )


def test__run_without_dtype_in_float32():
    linear = torch.nn.Linear(4, 2)
    x = torch.rand(3, 4)
    dtypes = []

    outputs = ForwardAutocast(None, "cpu").run(
        _linear_forward, linear, x, dtypes
    )

    assert dtypes == [torch.float32]
    torch.testing.assert_close(outputs["y"].to_tensor(), linear(x))


def test__run_in_bfloat16_with_float32_outputs():
    linear = torch.nn.Linear(4, 2)
    x = torch.rand(3, 4)
    dtypes = []

    outputs = ForwardAutocast("bfloat16", "cpu").run(
        _linear_forward, linear, x, dtypes
    )

    assert dtypes == [torch.bfloat16]
    assert outputs["y"].dtype == torch.float32
    assert outputs["index"].dtype == torch.int64
    expected = torch.nn.functional.linear(
        x.bfloat16(), linear.weight.bfloat16(), linear.bias.bfloat16()
    )
    torch.testing.assert_close(outputs["y"].to_tensor(), expected.float())


def test__backward_through_bfloat16_to_float32_parameters():
    linear = torch.nn.Linear(4, 2)

    outputs = ForwardAutocast("bfloat16", "cpu").run(
        _linear_forward, linear, torch.rand(3, 4), []
    )
    outputs["y"].to_tensor().sum().backward()

    assert linear.weight.dtype == torch.float32
    assert linear.weight.grad.dtype == torch.float32


@pytest.mark.parametrize(
    "setting",
    [
        PhlowerTrainerSetting(
            loss_setting={"name2loss": {}}, autocast_dtype="bfloat16"
        ),
        PhlowerPredictorSetting(
            selection_mode="best", autocast_dtype="bfloat16"
        ),
    ],
)
def test__from_setting(
    setting: PhlowerTrainerSetting | PhlowerPredictorSetting,
):
    dtypes = []

    outputs = ForwardAutocast.from_setting(setting).run(
        _linear_forward, torch.nn.Linear(4, 2), torch.rand(3, 4), dtypes
    )

    assert dtypes == [torch.bfloat16]
    assert outputs["y"].dtype == torch.float32


@pytest.mark.parametrize(
    "setting_class, kwargs",
    [
        (PhlowerTrainerSetting, {"loss_setting": {"name2loss": {}}}),
        (PhlowerPredictorSetting, {"selection_mode": "best"}),
    ],
)
def test__only_bfloat16_autocast(setting_class: type, kwargs: dict):
    with pytest.raises(pydantic.ValidationError):
        setting_class(**kwargs, autocast_dtype="float16")
