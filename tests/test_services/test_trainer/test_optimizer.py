from unittest import mock

import pytest
import torch

from phlower.services.trainer._optimizer import PhlowerOptimizerWrapper
from phlower.settings import PhlowerTrainerSetting


@pytest.mark.parametrize(
    "optimizer, optimizer_parameters, schedulers",
    [
        ("Adam", {"lr": 0.003}, []),
        ("SGD", {"lr": 0.1, "weight_decay": 0.01}, []),
        (
            "SGD",
            {"lr": 0.1, "weight_decay": 0.01},
            [
                {
                    "scheduler": "ReduceLROnPlateau",
                    "parameters": {"mode": "min", "patience": 12},
                }
            ],
        ),
    ],
)
def test__pass_kwargs_when_call_from_setting(
    optimizer: str, optimizer_parameters: dict, schedulers: list[dict]
):
    setting = PhlowerTrainerSetting(
        loss_setting={"name2loss": {}},
        optimizer_setting={
            "optimizer": optimizer,
            "parameters": optimizer_parameters,
        },
        scheduler_settings=schedulers,
    )

    with mock.patch.object(
        PhlowerOptimizerWrapper, "__init__", return_value=None
    ) as mocked:
        model = torch.nn.Linear(in_features=10, out_features=10)
        _ = PhlowerOptimizerWrapper.from_setting(setting, model=model)

        kwargs = mocked.call_args.kwargs
        assert kwargs["optimizer"] == optimizer
        assert kwargs["optimizer_kwargs"] == optimizer_parameters

        for scheduler in schedulers:
            name = scheduler["scheduler"]
            assert name in kwargs["schedulers"]
            assert kwargs["schedulers"][name] == scheduler["parameters"]


@pytest.mark.parametrize(
    "optimizer_name, lr, weight_decay, desired_optimizer",
    [
        ("Adam", 0.001, 0, torch.optim.Adam),
        ("Adam", 0.0003, 0, torch.optim.Adam),
        ("SGD", 0.0005, 0.01, torch.optim.SGD),
    ],
)
def test__optimizer_parameters(
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    desired_optimizer: type[torch.optim.Optimizer],
):
    model = torch.nn.Linear(in_features=10, out_features=10)
    optimizer = PhlowerOptimizerWrapper(
        parameters=model.parameters(),
        optimizer=optimizer_name,
        optimizer_kwargs={"lr": lr, "weight_decay": weight_decay},
        schedulers={},
    )

    assert isinstance(optimizer._optimizer, desired_optimizer)

    state_dict = optimizer.state_dict()
    params = state_dict["optimizer"]["param_groups"]
    assert len(params) == 1
    assert params[0]["lr"] == lr
    assert params[0]["weight_decay"] == weight_decay


@pytest.mark.parametrize(
    "schedulers, desired",
    [
        (
            {
                "ReduceLROnPlateau": {"mode": "min", "patience": 21},
                "StepLR": {"step_size": 30, "gamma": 0.2},
            },
            [
                torch.optim.lr_scheduler.ReduceLROnPlateau,
                torch.optim.lr_scheduler.StepLR,
            ],
        ),
        (
            {
                "CosineAnnealingLR": {"T_max": 10},
                "ConstantLR": {"factor": 0.5},
            },
            [
                torch.optim.lr_scheduler.CosineAnnealingLR,
                torch.optim.lr_scheduler.ConstantLR,
            ],
        ),
    ],
)
def test__scheduler_parameters(
    schedulers: dict, desired: list[type[torch.optim.Optimizer]]
):
    dummy = torch.nn.Linear(in_features=10, out_features=10)
    optimizer = PhlowerOptimizerWrapper(
        parameters=dummy.parameters(),
        optimizer="Adam",
        optimizer_kwargs={},
        schedulers=schedulers,
    )

    assert len(optimizer._schedulers) == len(schedulers)
    for i, _scheduler in enumerate(desired):
        isinstance(optimizer._schedulers[i], _scheduler)

    for i, _scheduler in enumerate(desired):
        params = schedulers[_scheduler.__name__]
        for k, v in params.items():
            assert getattr(optimizer._schedulers[i], k) == v


@pytest.mark.parametrize(
    "max_grad_norm, desired_weight_grad, desired_bias_grad",
    [
        (None, 0.75, 2.0),  # no clipping
        (10.0, 0.75, 2.0),  # the norm 5 is already below 10
        (1.0, 0.15, 0.4),  # scaled by 1 / 5
    ],
)
def test__clip_gradient_norm(
    max_grad_norm: float | None,
    desired_weight_grad: float,
    desired_bias_grad: float,
):
    model = torch.nn.Linear(in_features=4, out_features=4)
    optimizer = PhlowerOptimizerWrapper(
        parameters=model.parameters(),
        optimizer="SGD",
        max_grad_norm=max_grad_norm,
    )
    # The total L2 norm over both parameters is
    # sqrt(16 * 0.75^2 + 4 * 2^2) = sqrt(9 + 16) = 5
    model.weight.grad = torch.full((4, 4), 0.75)
    model.bias.grad = torch.full((4,), 2.0)

    optimizer.step_optimizer()

    torch.testing.assert_close(
        model.weight.grad, torch.full((4, 4), desired_weight_grad)
    )
    torch.testing.assert_close(
        model.bias.grad, torch.full((4,), desired_bias_grad)
    )
