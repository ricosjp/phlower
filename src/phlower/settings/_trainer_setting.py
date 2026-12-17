from __future__ import annotations

import pathlib
import socket
from functools import cached_property
from typing import Any, Literal, Self, cast

import pydantic
import torch
from pydantic import Field
from typing_extensions import deprecated

from phlower.settings._continue_settings import ContinueSetting
from phlower.settings._handler_settings import (
    EarlyStoppingSetting,
    HandlerSettingType,
)
from phlower.settings._optimizer_setting import (
    OptimizerSetting,
)
from phlower.settings._time_series_sliding_setting import (
    TimeSeriesSlidingSetting,
)
from phlower.utils import SchedulerSelector, get_logger
from phlower.utils.enums import TrainerInitializeType

_logger = get_logger(__name__)


class EachLossSetting(pydantic.BaseModel):
    variable: str
    """
    Name of the output variable to compute the loss of.
    """

    loss_function: str
    """
    Name of the loss function.
    """

    name: str
    """
    Name of the loss. Defaults to the name of the variable.
    """

    weight: float = 1.0
    """
    Weight of the loss when aggregating the losses of all variables.
    Defaults to 1.0.
    """

    mask: str | None = None
    """
    Name of a variable of shape (n_nodes, 1), set in model.fields.
    It is 1 on the nodes to compute the loss on and 0 elsewhere,
    so it must not be scaled (identity).
    Defaults to None.
    """

    # special keyward to forbid extra fields in pydantic
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    @pydantic.model_validator(mode="before")
    @classmethod
    def _default_name(cls, values: dict) -> dict:
        if values.get("name") is None:
            values = {**values, "name": values.get("variable")}
        return values


class LossSetting(pydantic.BaseModel):
    losses: list[EachLossSetting] = Field(default_factory=list)
    """
    Settings of the loss of each output variable.
    """

    name2loss: dict[str, str] | None = Field(
        None,
        deprecated=deprecated("name2loss is deprecated. Use losses instead."),
        exclude=True,
    )
    """
    Deprecated: Dictionary which maps name of target variable
    to name of loss function.
    """

    name2weight: dict[str, float] | None = Field(
        None,
        deprecated=deprecated("name2weight is deprecated. Use losses instead."),
        exclude=True,
    )
    """
    Deprecated: Dictionary which maps weight value to name of output variable.
    Defaults to None. If None, total loss value is calculated
     as summation of all loss values.
    """

    aggregation_method: Literal["sum", "mean"] = "sum"
    """
    Method to aggregate loss values for all variables.
    Choose from "sum" or "mean". Defaults to "sum".
    """

    # special keyward to forbid extra fields in pydantic
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    @pydantic.model_validator(mode="before")
    @classmethod
    def _backward_compatibility(cls, values: dict) -> dict:
        name2loss = values.get("name2loss")
        name2weight = values.get("name2weight")
        if not name2loss:
            if name2weight:
                raise ValueError("name2weight needs name2loss.")
            return values

        if values.get("losses"):
            raise ValueError("Cannot provide both 'losses' and 'name2loss'.")

        name2weight = name2weight or {}
        values = {**values}
        values["losses"] = [
            {
                "variable": variable,
                "loss_function": loss_function,
                "weight": name2weight.get(variable, 1.0),
            }
            for variable, loss_function in name2loss.items()
        ]
        values.pop("name2loss")
        values.pop("name2weight", None)
        return values

    @pydantic.model_validator(mode="after")
    def _check_unique(self) -> Self:
        names = [v.name for v in self.losses]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate loss names found: {names}")

        variables = self.loss_variable_names()
        if len(variables) != len(set(variables)):
            raise ValueError(f"Duplicate loss variables found: {variables}")
        return self

    def loss_names(self) -> list[str]:
        """get names of the losses

        Returns:
            list[str]: names of the losses
        """
        return [v.name for v in self.losses]

    def loss_variable_names(self) -> list[str]:
        """get variable names

        Returns:
            list[str]: variable names
        """
        return [v.variable for v in self.losses]


class NoiseSetting(pydantic.BaseModel):
    """Gaussian noise added to an input during training.

    The same noise is subtracted from the label which is the increment of
    the input, so that the model learns to correct the noise.

    The data is rescaled with the std `s'` of the noisy data.
    With `s` the std of the clean data fitted at preprocessing
    (of the input or of the increment respectively),
    `std` the std of the noise, `fraction` the fraction of the nodes
    receiving noise (fraction of ones in `mask`):
    s' = sqrt(s^2 + std^2 * fraction) and r = s / s', the model sees
    r * (scaled input + noise / s) and the label
    r * (scaled increment - noise / s). At prediction, the input is
    r * scaled input and the output is divided by r before the inverse
    scaling.

    With linear scalers other than standardize and std_scale, s is the
    scale of the scaler and r = 1. Nonlinear scalers are not supported.
    """

    input_variable: str
    """
    Name of the input of the model to add the noise to.
    """

    increment_variable: str
    """
    Name of the label of the model which is the increment of input_variable.
    """

    std: float = Field(gt=0)
    """
    Standard deviation of the noise, in the unit of the unscaled data.
    """

    mask: str | None = None
    """
    Name of a variable of shape (n_nodes, 1), set in model.fields, which is
    1 on the nodes receiving noise and 0 elsewhere.
    """

    fraction: float | None = Field(None, ge=0.0, le=1.0)
    """
    Fraction of the nodes receiving noise (mask 1) in the training data.
    Always computed and overwritten by the trainer, so a value set by
    the user is ignored. It is written in the saved setting, so that
    the predictor can recompute r.
    """

    # special keyward to forbid extra fields in pydantic
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)


class SchedulerSetting(pydantic.BaseModel):
    scheduler: str
    """
    Scheduler Class name defined in torch.optim.lr_schedulers.
    """

    parameters: dict[str, Any] = Field(default_factory=dict)
    """
    Parameters to pass when scheduler class is initialized.
    Allowed parameters depend on the scheduler you choose.
    """

    # special keyward to forbid extra fields in pydantic
    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.field_validator("scheduler")
    @classmethod
    def check_exist_scheduler(cls, name: str) -> str:
        if not SchedulerSelector.exist(name):
            raise ValueError(
                f"{name} is not defined as an scheduler in phlower. "
                "If you defined user defined scheduler, "
                "please use `register` function in "
                "`phlower.utils.SchedulerSelector`."
            )
        return name


class TrainerInitializerSetting(pydantic.BaseModel):
    type_name: str | TrainerInitializeType = "none"
    """
    Weight initializer type.
    """

    reference_directory: pathlib.Path | None = None
    """
    Reference directory to get weight.
    It is used when `pretrained` or `restart`
    """

    model_config = pydantic.ConfigDict(
        frozen=True, extra="forbid", validate_default=True
    )

    @pydantic.field_validator("type_name")
    @classmethod
    def check_exist_initializer(cls, name: str) -> str:
        if name not in TrainerInitializeType.__members__:
            raise ValueError(
                f"{name} is not defined initializer for PhlowerTrainer."
                "Choose from none, pretrained, restart."
            )
        return TrainerInitializeType[name]

    @pydantic.field_serializer("type_name")
    @classmethod
    def serialize_type_name(cls, value: str | TrainerInitializeType) -> str:
        if isinstance(value, TrainerInitializeType):
            return value.value
        return value

    @pydantic.field_serializer("reference_directory")
    @classmethod
    def serialize_reference_directory(
        cls, value: pathlib.Path | None
    ) -> str | None:
        if value is None:
            return None
        return str(value)


class ParallelSetting(pydantic.BaseModel):
    is_active: bool = True
    """
    If True, parallel processing is activated.
    """

    parallel_type: Literal["DDP", "FSDP2"] = "DDP"
    """
    Parallel processing type. Defaults to DDP.
    """

    world_size: int = 1
    """
    Number of processes to use. Defaults to 1.
    """

    backend: Literal["nccl", "gloo"] = "nccl"
    """
    Backend to use. Defaults to nccl
    """

    reshard_after_forward: Literal[False] = False
    """
    If True, reshard parameters after forward pass. Defaults to False.
    This controls the parameter behavior after forward and can trade
    off memory and communication.
    This parameter is only used when parallel_type is FSDP2.
    See: https://docs.pytorch.org/docs/2.9/distributed.fsdp.fully_shard.html
    """

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @cached_property
    def tcp_port(self) -> int:
        port: int = -1
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("localhost", 0))
            addr = s.getsockname()
            port = addr[1]

        assert port != -1, "Failed to get free tcp port"
        return port


class PhlowerTrainerSetting(pydantic.BaseModel):
    loss_setting: LossSetting = Field(default_factory=LossSetting)
    """
    setting for loss function
    """

    optimizer_setting: OptimizerSetting = Field(
        default_factory=lambda: OptimizerSetting()
    )
    """
    setting for optimizer
    """

    scheduler_settings: list[SchedulerSetting] = Field(default_factory=list)
    """
    setting for schedulers
    """

    handler_settings: list[HandlerSettingType] = Field(default_factory=list)
    """
    setting for handlers
    """

    n_epoch: int = 10
    """
    the number of epochs. Defaults to 10.
    """

    random_seed: int = 0
    """
    random seed. Defaults to 0
    """

    batch_size: int = 1
    """
    batch size. Defaults to 1
    """

    gradient_accumulation_steps: int = Field(1, ge=1)
    """
    Number of steps to accumulate gradients before performing an optimizer step.
    This is useful for simulating larger batch sizes when memory is limited.
    """

    num_workers: int = 0
    """
    the number of cores. Defaults to 0.
    """

    device: str = "cpu"
    """
    device name. Defaults to cpu. When auto is set, device is automatically
    set to gpu when available, otherwise cpu.
    """

    evaluation_for_training: bool = True
    """
    If True, evaluation for training dataset is performed
    """

    log_every_n_epoch: int = 1
    """
    dump log items every nth epoch
    """

    initializer_setting: TrainerInitializerSetting = Field(
        default_factory=lambda: TrainerInitializerSetting()
    )
    """
    setting for trainer initializer
    """

    lazy_load: bool = True
    """
    If True, data is loaded lazily.
    If False, all data is loaded at once.
    Defaults to True.
    """

    time_series_sliding: TimeSeriesSlidingSetting = Field(
        default_factory=lambda: TimeSeriesSlidingSetting()
    )
    """
    Setting for sliding window for time series data.
    Defaults to inactive.
    """

    noise: list[NoiseSetting] = Field(default_factory=list)
    """
    Noise added to the inputs during training.
    Defaults to no noise.
    """

    parallel_setting: ParallelSetting = Field(
        default_factory=lambda: ParallelSetting(is_active=False)
    )
    """
    Setting for parallel processing
    """

    non_blocking: bool = False
    """
    If True, non_blocking transfer is used when data is transferred to device.
    Defaults to False.
    """

    pin_memory: bool = False
    """
    If True, pin_memory is used in DataLoader.
    Defaults to False.
    """

    autocast_dtype: Literal["bfloat16"] | None = None
    """
    If set, forward passes run in mixed precision with torch.autocast in
    this dtype: matrix products in bfloat16; parameters, gradients,
    optimizer state and outputs in float32. Defaults to None (float32).
    """

    evaluate_context_manager: Literal[
        "inference_mode", "no_grad", "enable_grad"
    ] = "inference_mode"
    """
    Context manager to use during evaluation.
    Choose from "no_grad" or "inference_mode".
    Defaults to "inference_mode".
    """

    continue_setting: ContinueSetting = pydantic.Field(
        default_factory=lambda: ContinueSetting(is_active=False)
    )
    """
    Setting for continue training. Defaults to None.
    If not None, it is used to continue training with modified parameters.
    """

    # NOTE: here, we don't check whether name of error handlers exists or not,
    # because the error handlers can be user defined.
    error_handlers: list[str] = pydantic.Field(default_factory=list)
    """
    List of error handler names to handle training termination.
    If the training is terminated by a handler,
    the error handlers will be called in order.
    """

    # special keyward to forbid extra fields in pydantic
    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    @pydantic.model_validator(mode="after")
    def _check_unique_noise(self) -> Self:
        for key in ("input_variable", "increment_variable"):
            names = [getattr(v, key) for v in self.noise]
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate {key} found in noise: {names}")
        return self

    def get_early_stopping_patience(self) -> int | None:
        for setting in self.handler_settings:
            if setting.handler != "EarlyStopping":
                continue

            setting = cast(EarlyStoppingSetting, setting)
            return setting.get_patience()

        return None

    @pydantic.field_validator("device", mode="before")
    @classmethod
    def _resolve_device(cls, device: str) -> str:
        if device != "auto":
            return device

        if torch.cuda.is_available():
            return "cuda:0"

        return "cpu"

    def get_device(self, rank: int | None = None) -> torch.device:
        if self.parallel_setting.is_active:
            if self.parallel_setting.backend == "gloo":
                return torch.device("cpu")
            if rank is None:
                raise ValueError(
                    "rank must be specified in parallel processing"
                )
            return torch.device(f"cuda:{rank}")

        return torch.device(self.device)
