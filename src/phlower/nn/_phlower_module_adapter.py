from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import torch
from phlower_tensor import ISimulationField
from phlower_tensor.collections import (
    IPhlowerTensorCollections,
    phlower_tensor_collection,
)
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from phlower.nn._core_modules import (
    GCN,
    MLP,
    EnEquivariantMLP,
    IsoGCN,
    TransolverAttention,
    get_module,
)
from phlower.nn._interface_module import (
    IPhlowerCoreModule,
    IPhlowerModuleAdapter,
    IReadonlyReferenceGroup,
)
from phlower.nn._utils import attach_location_to_error_message
from phlower.settings._group_setting import ModuleSetting
from phlower.utils import FieldDataOverwriteContext, get_logger
from phlower.utils.calculation_state import CalculationState
from phlower.utils.typing import PhlowerForwardHook

from ._utils import attach_debug_helper

_logger = get_logger(__name__)


class PhlowerModuleAdapter(torch.nn.Module, IPhlowerModuleAdapter):
    """This layer handles common attributes for all PhlowerLayers.
    Example: no_grad
    """

    @classmethod
    def from_setting(cls, setting: ModuleSetting) -> PhlowerModuleAdapter:
        layer = get_module(setting.nn_type).from_setting(setting.nn_parameters)
        mod = PhlowerModuleAdapter(
            layer,
            name=setting.name,
            input_keys=setting.input_keys,
            output_key=setting.output_key,
            destinations=setting.destinations,
            no_grad=setting.no_grad,
            n_nodes=setting.nn_parameters.get_n_nodes(),
            coeff=setting.coeff,
            promoting_keys=setting.input_keys_promoting_to_field,
            checkpoint=setting.checkpoint,
            autocast=setting.autocast,
        )
        attach_debug_helper(mod, setting.debug_parameters)
        return mod

    def __init__(
        self,
        layer: IPhlowerCoreModule,
        name: str,
        input_keys: list[str],
        output_key: str,
        destinations: list[str],
        no_grad: bool,
        n_nodes: list[int],
        coeff: float,
        promoting_keys: list[str] | None = None,
        checkpoint: bool = False,
        autocast: bool = True,
        **kwards,
    ) -> None:
        super().__init__(**kwards)
        self._layer = layer
        self._name = name
        self._no_grad = no_grad
        self._input_keys = input_keys
        self._destinations = destinations
        self._output_key = output_key
        self._n_nodes = n_nodes
        self._coeff = coeff
        self._promotion_input_keys = promoting_keys or []
        self._checkpoint = checkpoint
        self._autocast = autocast
        if checkpoint and type(layer) not in (
            MLP,
            GCN,
            IsoGCN,
            EnEquivariantMLP,
            TransolverAttention,
        ):
            raise ValueError(
                f"Activation checkpoint is not supported for {name}: "
                f"{type(layer).__name__}. "
                "Supported modules: MLP, GCN, IsoGCN, EnEquivariantMLP, "
                "TransolverAttention."
            )

        self._forward_post_hooks: list[PhlowerForwardHook] = []
        self._finalize_hooks: list[Callable[[], None]] = []
        self._parent_prefix = ""

    @property
    def input_keys(self) -> list[str]:
        return self._input_keys

    def get_destinations(self) -> list[str]:
        return self._destinations

    def get_unique_name(self) -> str:
        return self._parent_prefix + self._name

    def register_phlower_forward_hook(self, hook: PhlowerForwardHook) -> None:
        self._forward_post_hooks.append(hook)

    def register_phlower_finalize_debug_hook(
        self, hook: Callable[[], None]
    ) -> None:
        self._finalize_hooks.append(hook)

    def resolve(
        self, *, parent: IReadonlyReferenceGroup | None, **kwards
    ) -> None:
        self._layer.resolve(parent=parent, **kwards)
        if parent is not None:
            self._parent_prefix = parent.get_unique_name() + "."

    def get_n_nodes(self) -> list[int]:
        return self._n_nodes

    def get_display_info(self) -> str:
        if not self._layer.need_reference():
            return (
                f"nn_type: {self._layer.get_nn_name()}\n"
                f"n_nodes: {self.get_n_nodes()}"
            )

        return (
            f"nn_type: {self._layer.get_nn_name()}\n"
            f"n_nodes: {self.get_n_nodes()} \n"
            f"reference: {self._layer.get_reference_name()}"
        )

    def draw(self, output_directory: Path, recursive: bool): ...

    @property
    def name(self) -> str:
        return self._name

    @attach_location_to_error_message
    def forward(
        self,
        data: IPhlowerTensorCollections,
        *,
        field_data: ISimulationField | None = None,
        state: CalculationState | None = None,
        **kwards,
    ) -> IPhlowerTensorCollections:
        if self._checkpoint and not self._no_grad and torch.is_grad_enabled():
            if any(True for _ in self._layer.buffers()):
                raise ValueError(
                    "Activation checkpoint does not support modules with "
                    f"buffers: {self.get_unique_name()}"
                )
            inputs = data.mask(self._input_keys)

            def recompute(*_tensors: torch.Tensor) -> IPhlowerTensorCollections:
                # _tensors is unused: replay reads the captured inputs,
                # field_data, state and kwards, plus self._layer's parameters.
                # Non-reentrant checkpoint re-runs _forward during backward,
                # so none of them may change until backward completes.
                return self._forward(
                    inputs, field_data=field_data, state=state, **kwards
                )

            # Pass the raw tensors for device/RNG detection; keep Phlower's
            # wrappers in inputs to preserve dimensions and shape metadata.
            ret = activation_checkpoint(
                recompute,
                *(v.to_tensor() for v in inputs.values()),
                use_reentrant=False,
                preserve_rng_state=True,
            )
        else:
            ret = self._forward(
                data, field_data=field_data, state=state, **kwards
            )

        # Debug hooks must run once, not again during recomputation.
        for hook in self._forward_post_hooks:
            hook(
                name=self._name,
                unique_name=self.get_unique_name(),
                result=ret,
                state=state,
            )
        return ret

    def _forward(
        self,
        data: IPhlowerTensorCollections,
        *,
        field_data: ISimulationField | None = None,
        state: CalculationState | None = None,
        **kwards,
    ) -> IPhlowerTensorCollections:
        # Some layers pop inputs, so build a fresh collection on every replay.
        inputs = phlower_tensor_collection(
            {key: data[key] for key in self._input_keys}
        )
        precision = nullcontext()
        if not self._autocast:
            inputs, precision = _without_autocast(inputs)

        with (
            FieldDataOverwriteContext(
                inputs, field_data, self._promotion_input_keys
            ) as context,
            torch.no_grad() if self._no_grad else nullcontext(),
            precision,
        ):
            result = self._coeff * self._layer.forward(
                context.source,
                field_data=context.field_data,
                state=state,
                **kwards,
            )
            return phlower_tensor_collection({self._output_key: result})

    def get_core_module(self) -> IPhlowerCoreModule:
        return self._layer

    def finalize_debug(self) -> None:
        for hook in self._finalize_hooks:
            hook()


def _without_autocast(
    inputs: IPhlowerTensorCollections,
) -> tuple[IPhlowerTensorCollections, AbstractContextManager]:
    """Inputs cast to float32 and a context that disables autocast, if
    autocast is enabled on the device of the inputs."""
    device_type = next(iter(inputs.values())).device.type
    if not torch.is_autocast_enabled(device_type):
        return inputs, nullcontext()

    lower = (torch.bfloat16, torch.float16)
    return (
        inputs.apply(
            lambda v: v.to(dtype=torch.float32) if v.dtype in lower else v
        ),
        torch.autocast(device_type, enabled=False),
    )
