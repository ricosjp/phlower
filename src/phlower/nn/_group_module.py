from __future__ import annotations

import pathlib
from collections.abc import Callable
from functools import partial
from typing import TypeVar

import dagstream
import torch
from phlower_tensor import ISimulationField
from phlower_tensor.collections import (
    IPhlowerTensorCollections,
    phlower_tensor_collection,
    reduce_stack,
    reduce_update,
)

from phlower.io._files import IPhlowerCheckpointFile
from phlower.nn._interface_iteration_solver import (
    IFIterationSolver,
    IOptimizeProblem,
)
from phlower.nn._interface_module import (
    IGenericPhlowerCoreModule,
    IPhlowerCoreModule,
    IPhlowerGroup,
    IPhlowerModuleAdapter,
    IReadonlyReferenceGroup,
)
from phlower.nn._iteration_solvers import EmptySolver, get_iteration_solver
from phlower.nn._phlower_module_adapter import (
    PhlowerModuleAdapter,
)
from phlower.nn._preset_group_module_adapter import (
    PhlowerPresetGroupModuleAdapter,
)
from phlower.nn._utils import (
    attach_location_to_error_message,
    autocast_context,
)
from phlower.services.drawers import MermaidDrawer
from phlower.settings._group_setting import (
    AdaptorGroupModuleSetting,
    GroupInputSetting,
    GroupModuleSetting,
    ModuleSetting,
    PrefixSortingAdaptorSetting,
)
from phlower.settings._preset_group_setting import PresetGroupModuleSetting
from phlower.utils import FieldDataOverwriteContext
from phlower.utils.calculation_state import CalculationState
from phlower.utils.enums import TrainerSavedKeyType
from phlower.utils.typing import PhlowerForwardHook

TargetFunctionType = Callable[
    [IPhlowerTensorCollections], IPhlowerTensorCollections
]


class _GroupOptimizeProblem(IOptimizeProblem):
    def __init__(
        self,
        initials: IPhlowerTensorCollections,
        step_forward: TargetFunctionType,
        steady_mode: bool = False,
    ):
        self._step_forward = step_forward

        # Copy not to update during optimizing
        self._fixed_initials = phlower_tensor_collection(
            {k: initials[k] for k in initials.keys()}
        )
        self._steady_mode = steady_mode

    def step_forward(
        self, h: IPhlowerTensorCollections
    ) -> IPhlowerTensorCollections:
        return self._step_forward(h)

    def gradient(
        self,
        h: IPhlowerTensorCollections,
        update_keys: list[str],
        operator_keys: list[str] | None = None,
    ) -> IPhlowerTensorCollections:
        if operator_keys:
            operator_value = self._step_forward(h).mask(operator_keys)
        else:
            operator_value = self._step_forward(h).mask(update_keys) - h.mask(
                update_keys
            )

        if self._steady_mode:
            # R(u) = - D[u] dt
            residuals = operator_value * -1.0
        else:
            # R(u) = v - u(t) - D[u] dt
            residuals = (
                h.mask(update_keys)
                - self._fixed_initials.mask(update_keys)
                - operator_value
            )

        return residuals


T = TypeVar("T")


def _validate_settings(setting_type: type[T], items: list[dict | T]) -> list[T]:
    return [
        setting_type(**item) if not isinstance(item, setting_type) else item
        for item in items
    ]


class PhlowerGroupModule(
    torch.nn.Module,
    IPhlowerModuleAdapter,
    IReadonlyReferenceGroup,
    IPhlowerGroup,
):
    @classmethod
    def from_setting(cls, setting: GroupModuleSetting) -> PhlowerGroupModule:
        _modules: list[IPhlowerModuleAdapter] = []
        for _setting in setting.modules:
            if isinstance(_setting, GroupModuleSetting):
                _layer = PhlowerGroupModule.from_setting(_setting)
                _modules.append(_layer)
                continue

            if isinstance(_setting, PresetGroupModuleSetting):
                _layer = PhlowerPresetGroupModuleAdapter.from_setting(_setting)
                _modules.append(_layer)
                continue

            if isinstance(_setting, ModuleSetting):
                _layer = PhlowerModuleAdapter.from_setting(_setting)
                _modules.append(_layer)
                continue

            if isinstance(_setting, AdaptorGroupModuleSetting):
                _layer = PhlowerAdaptorGroupModule.from_setting(_setting)
                _modules.append(_layer)
                continue

            raise NotImplementedError()

        solver_cls = get_iteration_solver(setting.solver_type)

        return PhlowerGroupModule(
            modules=_modules,
            name=setting.name,
            no_grad=setting.no_grad,
            inputs=setting.inputs,
            output_keys=setting.get_output_keys(),
            destinations=setting.destinations,
            is_steady_problem=setting.is_steady_problem,
            iteration_solver=solver_cls.from_setting(setting.solver_parameters),
            time_series_length=setting.time_series_length,
            promotion_input_keys=setting.get_promotion_input_keys(),
            autocast=setting.autocast,
        )

    def __init__(
        self,
        modules: list[IPhlowerModuleAdapter],
        name: str,
        no_grad: bool,
        inputs: list[dict | GroupInputSetting],
        destinations: list[str],
        output_keys: list[str],
        is_steady_problem: bool = False,
        iteration_solver: IFIterationSolver | None = None,
        time_series_length: int | None = None,
        promotion_input_keys: list[str] | None = None,
        autocast: bool = True,
        **kwards,
    ) -> None:
        super().__init__(**kwards)
        if iteration_solver is None:
            iteration_solver = EmptySolver()

        self._phlower_modules = modules
        self._name = name
        self._no_grad = no_grad
        self._inputs = _validate_settings(GroupInputSetting, inputs)
        self._destinations = destinations
        self._output_keys = output_keys
        self._is_steady_problem = is_steady_problem
        self._iteration_solver = iteration_solver
        self._time_series_length = time_series_length or 0
        self._promotion_input_keys = promotion_input_keys or []
        self._autocast = autocast

        assert self._time_series_length >= -1
        self._parent_prefix = ""
        self._post_hooks: list[PhlowerForwardHook] = []
        self._finalize_hooks: list[Callable[[], None]] = []

        self._stream = self.resolve()
        for _module in self._phlower_modules:
            self.add_module(_module.name, _module)

    @property
    def input_keys(self) -> list[str]:
        return [v.name for v in self._inputs]

    @property
    def name(self) -> str:
        return self._name

    def do_time_series_iteration(self, data: IPhlowerTensorCollections) -> bool:
        if self._time_series_length == -1:
            # NOTE: -1 loops over the time axis of the inputs. Inputs without
            # a time axis are one time step, such as those of a rollout step.
            return data.get_time_series_length() > 0
        return self._time_series_length > 0

    def get_display_info(self) -> str:
        return (
            f"input_keys: {self.input_keys}\noutput_keys: {self._output_keys}"
        )

    def get_n_nodes(self) -> list[int] | None:
        return None

    def get_unique_name(self) -> str:
        return self._parent_prefix + self.name

    def register_phlower_forward_hook(self, hook: PhlowerForwardHook) -> None:
        self._post_hooks.append(hook)

    def register_phlower_finalize_debug_hook(
        self, hook: Callable[[], None]
    ) -> None:
        return self._finalize_hooks.append(hook)

    def resolve(
        self, *, parent: IReadonlyReferenceGroup | None = None, **kwards
    ) -> dagstream.DagStream:
        if parent is not None:
            self._parent_prefix = parent.get_unique_name() + "."

        for module in self._phlower_modules:
            module.resolve(parent=self)

        # topological-sort
        stream = dagstream.DagStream()
        _nodes = stream.emplace(*self._phlower_modules)
        for i, _emplace in enumerate(_nodes):
            _emplace.display_name = self._phlower_modules[i].name

        # ordering
        name2nodes = {node.display_name: node for node in _nodes}
        for module in self._phlower_modules:
            dest_names = module.get_destinations()
            name2nodes[module.name].precede(
                *[name2nodes[name] for name in dest_names], pipe=True
            )

        return stream

    def draw(
        self, output_directory: pathlib.Path | str, recursive: bool = True
    ):
        # TODO: Need to apply Dependency Injection. Use composition pattern.
        drawer = MermaidDrawer()

        if isinstance(output_directory, str):
            output_directory = pathlib.Path(output_directory)

        if not output_directory.exists():
            output_directory.mkdir(parents=True, exist_ok=True)

        drawer.output(
            self._phlower_modules, output_directory / f"{self.name}.mmd"
        )

        if not recursive:
            return

        for module in self._phlower_modules:
            module.draw(output_directory, recursive=recursive)

    @attach_location_to_error_message
    def forward(
        self,
        data: IPhlowerTensorCollections,
        *,
        field_data: ISimulationField,
        state: CalculationState | None = None,
        **kwards,
    ) -> IPhlowerTensorCollections:

        with autocast_context(data, enabled=self._autocast) as data:
            with (
                FieldDataOverwriteContext(
                    source=data,
                    field=field_data,
                    replacement_keys=self._promotion_input_keys,
                ) as context,
            ):
                if self.do_time_series_iteration(context.source):
                    return self._forward_time_series(
                        context.source,
                        field_data=context.field_data,
                        state=state,
                        **kwards,
                    )

                return self._forward(
                    context.source,
                    field_data=context.field_data,
                    state=state,
                    **kwards,
                )

    def _forward_time_series(
        self,
        data: IPhlowerTensorCollections,
        *,
        field_data: ISimulationField,
        state: CalculationState | None = None,
        **kwards,
    ) -> IPhlowerTensorCollections:
        results: list[IPhlowerTensorCollections] = []

        assert isinstance(self._time_series_length, int)
        _time_series_length = (
            self._time_series_length
            if self._time_series_length > 0
            else data.get_time_series_length()
        )
        if _time_series_length == 0:
            raise ValueError(
                f"The inputs of {self.name} have no time axis to iterate over."
            )

        for time_index in range(_time_series_length):
            inputs = data.snapshot(time_index).clone()

            if time_index != 0:
                last_result = results[-1].clone()
                inputs.update(last_result, overwrite=True)

            results.append(
                self._forward(
                    inputs, field_data=field_data, state=state, **kwards
                )
            )

        return reduce_stack(results, to_time_series=True)

    def _forward(
        self,
        data: IPhlowerTensorCollections,
        *,
        field_data: ISimulationField,
        state: CalculationState | None = None,
        **kwards,
    ) -> IPhlowerTensorCollections:
        step_forward = partial(
            self.step_forward, field_data=field_data, state=state, **kwards
        )
        self._inputs_requires_grad(data)

        problem = _GroupOptimizeProblem(
            initials=data,
            step_forward=step_forward,
            steady_mode=self._is_steady_problem,
        )

        self._iteration_solver.zero_residuals()

        return self._iteration_solver.run(initial_values=data, problem=problem)

    def _inputs_requires_grad(self, data: IPhlowerTensorCollections) -> None:
        keys = [v.name for v in self._inputs if v.requires_grad]
        if len(keys) == 0:
            return

        data.requires_grad_(True, keys=keys)

    def step_forward(
        self,
        data: IPhlowerTensorCollections,
        *,
        field_data: ISimulationField,
        state: CalculationState | None = None,
        **kwards,
    ) -> IPhlowerTensorCollections:
        results = phlower_tensor_collection({})

        # construct (and check dags)
        dag_modules = self._stream.construct()

        while dag_modules.is_active:
            nodes = dag_modules.get_ready()
            for node in nodes:
                if node.n_predecessors == 0:
                    # NOTE: just in case, we pass new referece
                    # to the original data to avoid updating it.
                    inputs = phlower_tensor_collection({}) | data
                    node.receive_args(inputs)

                args = reduce_update(node.get_received_args())
                _module: PhlowerModuleAdapter = node.get_user_function()
                _result = _module.forward(
                    args, field_data=field_data, state=state, **kwards
                )

                dag_modules.send(node.mut_name, _result)
                dag_modules.done(node.mut_name)

                if dag_modules.check_last(node):
                    results.update(_result)

        return results

    def get_destinations(self) -> list[str]:
        return self._destinations

    def search_module(
        self, name: str, return_adaptor: bool = False
    ) -> IPhlowerCoreModule | IPhlowerModuleAdapter:
        for _module in self._phlower_modules:
            if _module.name != name:
                continue
            if return_adaptor:
                return _module
            return _module.get_core_module()

        raise KeyError(f"Module {name} is not found in group {self.name}.")

    def load_checkpoint_file(
        self,
        checkpoint_file: IPhlowerCheckpointFile,
        map_location: str | dict | None = None,
        weights_only: bool = True,
        decrypt_key: bytes | None = None,
    ) -> None:
        if weights_only is False:
            raise ValueError(
                "weights_only = False is deprecated. "
                "Only weights_only=True is allowed."
            )

        content = checkpoint_file.load(
            map_location=map_location,
            decrypt_key=decrypt_key,
        )

        key_name = TrainerSavedKeyType.model_state_dict.name
        if key_name not in content:
            raise KeyError(
                f"Key named {key_name} is not found in "
                f"{checkpoint_file.file_path}"
            )
        self.load_state_dict(content[TrainerSavedKeyType.model_state_dict.name])

    def get_core_module(self) -> IPhlowerCoreModule:
        return self

    def finalize_debug(self) -> None:
        for hook in self._finalize_hooks:
            hook()

        for m in self._phlower_modules:
            m.finalize_debug()


# region AdaptorGroupModule

# TODO: Need to refactor this class to be a subgroup module
# of PhlowerGroupModule.
# Considering the relationship between PhlowerModuleAdapter and
# PhlowerCoreModule, this class also should be implemented as such.
# But, it has a large impact on the current implementation. \
# So, we will refactor this class later.


class PhlowerAdaptorGroupModule(
    torch.nn.Module,
    IPhlowerModuleAdapter,
):
    @classmethod
    def from_setting(
        cls, setting: AdaptorGroupModuleSetting
    ) -> PhlowerAdaptorGroupModule:
        return PhlowerAdaptorGroupModule(
            name=setting.name,
            no_grad=setting.no_grad,
            input_keys=setting.get_input_keys(),
            destinations=setting.destinations,
            output_keys=setting.get_output_keys(),
            adaptor_setting=setting.adaptor_setting,
            group=PhlowerGroupModule.from_setting(setting.network),
        )

    @classmethod
    def get_nn_name(cls) -> str:
        return "AdaptorGroup"

    @classmethod
    def need_reference(cls) -> bool:
        return False

    def __init__(
        self,
        name: str,
        no_grad: bool,
        input_keys: list[str],
        destinations: list[str],
        output_keys: list[str],
        adaptor_setting: dict | PrefixSortingAdaptorSetting,
        group: PhlowerGroupModule,
    ) -> None:
        super().__init__()

        self._name = name
        self._no_grad = no_grad
        self._input_keys = input_keys
        self._destinations = destinations
        self._output_keys = output_keys
        self._adaptor_setting = (
            adaptor_setting
            if isinstance(adaptor_setting, PrefixSortingAdaptorSetting)
            else PrefixSortingAdaptorSetting(**adaptor_setting)
        )
        self._group = group
        self._parent_prefix = ""

    def forward(
        self,
        data: IPhlowerTensorCollections,
        *,
        field_data: ISimulationField | None = None,
        **kwards,
    ) -> IPhlowerTensorCollections:

        results = phlower_tensor_collection({})

        for prefix_setting in self._adaptor_setting.prefix_settings:
            prefix = prefix_setting.prefix
            options = prefix_setting.forward_options

            masked_inputs = phlower_tensor_collection(
                {
                    k.removeprefix(prefix): v
                    for k, v in data.items()
                    if k.startswith(prefix)
                }
            )

            out = self._group(
                masked_inputs,
                field_data=field_data,
                **kwards,
                **options,
            )

            # rename
            renamed_out = phlower_tensor_collection(
                {f"{prefix}{k}": v for k, v in out.items()}
            )

            results.update(renamed_out, overwrite=False)

        return results

    @property
    def name(self) -> str:
        return self._name

    def get_reference_name(self) -> str | None:
        return None

    def get_unique_name(self) -> str:
        return self._parent_prefix + self.name

    def resolve(
        self, *, parent: IReadonlyReferenceGroup | None = None, **kwards
    ) -> None:
        self._group.resolve(parent=self, **kwards)
        if parent is not None:
            self._parent_prefix = parent.get_unique_name() + "."

    def get_destinations(self) -> list[str]:
        return self._destinations

    def get_n_nodes(self) -> list[int] | None:
        return self._group.get_n_nodes()

    def get_display_info(self) -> str:
        return (
            f"input_keys: {self._input_keys}\noutput_keys: {self._output_keys}"
        )

    def draw(self, output_directory: pathlib.Path, recursive: bool):
        self._group.draw(output_directory, recursive)

    def get_core_module(
        self,
    ) -> IGenericPhlowerCoreModule:
        return self._group.get_core_module()

    def register_phlower_forward_hook(self, hook: PhlowerForwardHook) -> None:
        self._group.register_phlower_forward_hook(hook)

    def register_phlower_finalize_debug_hook(
        self, hook: Callable[[], None]
    ) -> None:
        self._group.register_phlower_finalize_debug_hook(hook)

    def finalize_debug(self) -> None:
        """
        Run finalize debug hooks.
        If no finalize debug hook is registered, this method does nothing.
        """
        self._group.finalize_debug()


# endregion
