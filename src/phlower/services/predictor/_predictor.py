from __future__ import annotations

import pathlib
from collections.abc import Iterator
from typing import Literal, overload

import torch
from phlower_tensor import IPhlowerArray
from phlower_tensor.collections import IPhlowerTensorCollections
from torch.utils.data import DataLoader

from phlower.data import (
    DataLoaderBuilder,
    IPhlowerDataset,
    LazyPhlowerDataset,
    LumpedTensorData,
    OnMemoryPhlowerDataSet,
)
from phlower.io import PhlowerDirectory, select_snapshot_file
from phlower.nn import PhlowerGroupModule
from phlower.services.predictor._result import (
    PhlowerInverseScaledPredictionResult,
    PhlowerPredictionResult,
)
from phlower.services.predictor._rollout import Rollout
from phlower.services.preprocessing import PhlowerScalingService
from phlower.services.utils import (
    ForwardAutocast,
    SlidingWindowHelper,
    create_noise_aware_scaler,
    merge_slided_outputs,
)
from phlower.settings import (
    PhlowerModelSetting,
    PhlowerPredictorSetting,
    PhlowerSetting,
)
from phlower.utils import get_logger, now_datetime_string
from phlower.utils.calculation_state import CalculationState

_logger = get_logger(__name__)


class PhlowerPredictor:
    @classmethod
    def from_pathes(
        cls,
        model_directory: pathlib.Path | str,
        predict_setting_yaml: pathlib.Path,
        scaling_setting_yaml: pathlib.Path | None = None,
        decrypt_key: bytes | None = None,
    ) -> PhlowerPredictor:
        """Create PhlowerPredictor from pathes

        Args:
            model_directory: pathlib.Path | str
                Model directory
            predict_setting_yaml: pathlib.Path
                Predict setting yaml file
            scaling_setting_yaml: pathlib.Path | None
                Scaling setting yaml file. Defaults to None.
            decrypt_key: bytes | None
                Decrypt key. Defaults to None.

        Returns:
            PhlowerPredictor: PhlowerPredictor
        """

        predict_setting = PhlowerSetting.read_yaml(
            predict_setting_yaml, decrypt_key=decrypt_key
        )

        if scaling_setting_yaml is None:
            return PhlowerPredictor(
                model_directory=model_directory,
                predict_setting=predict_setting.prediction,
            )

        scaling_setting = PhlowerSetting.read_yaml(
            scaling_setting_yaml, decrypt_key=decrypt_key
        )
        return PhlowerPredictor(
            model_directory=model_directory,
            predict_setting=predict_setting.prediction,
            scaling_setting=scaling_setting,
            decrypt_key=decrypt_key,
        )

    def __init__(
        self,
        model_directory: pathlib.Path | str,
        predict_setting: PhlowerPredictorSetting,
        scaling_setting: PhlowerSetting | None = None,
        decrypt_key: bytes | None = None,
    ):
        self._model_directory = PhlowerDirectory(model_directory)
        self._predict_setting = predict_setting

        if scaling_setting is not None:
            self._scalers = PhlowerScalingService.from_setting(scaling_setting)
        else:
            self._scalers = None

        saved_setting = _load_saved_setting(
            model_directory=self._model_directory,
            file_basename=predict_setting.saved_setting_filename,
            decrypt_key=decrypt_key,
        )
        self._model_setting = saved_setting.model
        # NOTE: it is necessary to resolve information of modules
        #  which need reference module.
        # Resolving cost is O(N). N is the number of modules
        self._model_setting.resolve()

        self._model = _load_model(
            model_directory=self._model_directory,
            model_setting=self._model_setting,
            selection_mode=self._predict_setting.selection_mode,
            device=self._predict_setting.device,
            target_epoch=self._predict_setting.target_epoch,
            decrypt_key=decrypt_key,
        )

        if self._predict_setting.use_inference_mode:
            self._predict_context_manager = torch.inference_mode
        else:
            self._predict_context_manager = torch.no_grad

        scaling = None if scaling_setting is None else scaling_setting.scaling
        self._noise_scaler = create_noise_aware_scaler(
            saved_setting.model_copy(update={"scaling": scaling})
        )
        self._autocast = ForwardAutocast.from_setting(self._predict_setting)
        self._rollout = self._create_rollout()

    def _determine_label_key_map(self) -> dict[str, str]:
        to_scaler_name: dict[str, str] = {}

        for label in self._model_setting.labels:
            if len(label.members) != 1:
                _logger.info(
                    f"Scaler name for {label.name} cannot be determined "
                    f"because members are not unique: {label.members}"
                )
                continue
            to_scaler_name[label.name] = label.members[0].name

        return to_scaler_name

    def _determine_output_key_map(self) -> dict[str, str]:
        label_key_map = self._determine_label_key_map()
        return self._predict_setting.output_to_scaler_name | label_key_map

    def _determine_prediction_key_map(self) -> dict[str, str]:
        key_map = self._determine_output_key_map()
        if self._rollout is not None:
            key_map |= self._rollout.state_key_map()
        return key_map

    def _create_rollout(self) -> Rollout | None:
        if self._predict_setting.rollout is None:
            return None
        if self._scalers is None:
            raise ValueError("rollout needs the scaling setting.")

        return Rollout.from_setting(
            self._predict_setting.rollout,
            model_setting=self._model_setting,
            output_key_map=self._determine_output_key_map(),
            scalers=self._scalers,
            noise_scaler=self._noise_scaler,
            autocast=self._autocast,
        )

    @overload
    def predict(
        self,
        preprocessed_data: list[dict[str, IPhlowerArray]],
        perform_inverse_scaling: Literal[False],
        disable_dimensions: bool = False,
        decrypt_key: bytes | None = None,
        return_only_prediction: bool = False,
    ) -> Iterator[PhlowerPredictionResult]:
        """Predict data and return prediction result without inverse scaling

        Args:
            preprocessed_data: list[dict[str, IPhlowerArray]]
                Preprocessed data
            perform_inverse_scaling: bool
                If True, perform inverse scaling
            disable_dimensions: bool
                If True, disable dimensions
            decrypt_key: bytes | None
                Decrypt key
            return_only_prediction: bool
                If True, return only prediction

        Returns
        -------
        Iterator[PhlowerPredictionResult]: Prediction result
        """
        ...

    @overload
    def predict(
        self,
        preprocessed_data: list[dict[str, IPhlowerArray]],
        perform_inverse_scaling: Literal[True],
        disable_dimensions: bool = False,
        decrypt_key: bytes | None = None,
        return_only_prediction: bool = False,
    ) -> Iterator[PhlowerInverseScaledPredictionResult]:
        """Predict data and return prediction result with inverse scaling

        Args:
            preprocessed_data: list[dict[str, IPhlowerArray]]
                Preprocessed data
            perform_inverse_scaling: bool
                If True, perform inverse scaling
            disable_dimensions: bool
                If True, disable dimensions
            decrypt_key: bytes | None
                Decrypt key
            return_only_prediction: bool
                If True, return only prediction

        Returns
        -------
        Iterator[PhlowerInverseScaledPredictionResult]: Prediction result
        """
        ...

    @overload
    def predict(
        self,
        preprocessed_data: list[pathlib.Path],
        perform_inverse_scaling: Literal[False],
        disable_dimensions: bool = False,
        decrypt_key: bytes | None = None,
        return_only_prediction: bool = False,
    ) -> Iterator[PhlowerPredictionResult]:
        """
        Load data from files, make predictions, and
        return prediction results without inverse scaling

        Args:
            preprocessed_data: list[pathlib.Path]
                Preprocessed data
            perform_inverse_scaling: bool
                If True, perform inverse scaling
            disable_dimensions: bool
                If True, disable dimensions
            decrypt_key: bytes | None
                Decrypt key
            return_only_prediction: bool
                If True, return only prediction

        Returns
        -------
        Iterator[PhlowerPredictionResult]: Prediction result
        """
        ...

    @overload
    def predict(
        self,
        preprocessed_data: list[pathlib.Path],
        perform_inverse_scaling: Literal[True],
        disable_dimensions: bool = False,
        decrypt_key: bytes | None = None,
        return_only_prediction: bool = False,
    ) -> Iterator[PhlowerInverseScaledPredictionResult]:
        """
        Load data from files, make predictions, and
        return prediction results with inverse scaling

        Args:
            preprocessed_data: list[pathlib.Path]
                Preprocessed data
            perform_inverse_scaling: bool
                If True, perform inverse scaling
            disable_dimensions: bool
                If True, disable dimensions
            decrypt_key: bytes | None
                Decrypt key
            return_only_prediction: bool
                If True, return only prediction

        Returns
        -------
        Iterator[PhlowerInverseScaledPredictionResult]: Prediction result
        """
        ...

    def predict(
        self,
        preprocessed_data: list[dict[str, IPhlowerArray]] | list[pathlib.Path],
        perform_inverse_scaling: bool = False,
        disable_dimensions: bool = False,
        decrypt_key: bytes | None = None,
        return_only_prediction: bool = False,
    ) -> Iterator[
        PhlowerPredictionResult, PhlowerInverseScaledPredictionResult
    ]:
        data_loader = self._setup_dataloader(
            preprocessed_data,
            disable_dimensions=disable_dimensions,
            decrypt_key=decrypt_key,
        )

        if not perform_inverse_scaling:
            yield from self._predict(
                data_loader, return_only_prediction=return_only_prediction
            )
            return

        if self._scalers is None:
            raise ValueError(
                "scaler are not defined. "
                "Please check that your scaling setting"
                " is inputted when initializing this class."
            )
        yield from self._predict_with_inverse(
            data_loader, return_only_prediction=return_only_prediction
        )
        return

    def _setup_dataloader(
        self,
        preprocessed_data: list[pathlib.Path] | list[dict[str, IPhlowerArray]],
        disable_dimensions: bool = False,
        decrypt_key: bytes | None = None,
    ) -> DataLoader:
        dataset = self._create_dataset(
            preprocessed_data=preprocessed_data, decrypt_key=decrypt_key
        )
        builder = DataLoaderBuilder.from_setting(self._predict_setting)
        data_loader = builder.create(
            dataset,
            device=self._predict_setting.device,
            disable_dimensions=disable_dimensions,
            shuffle=False,
        )
        return data_loader

    def _create_dataset(
        self,
        preprocessed_data: list[pathlib.Path] | list[dict[str, IPhlowerArray]],
        decrypt_key: bytes | None = None,
    ) -> IPhlowerDataset:
        assert len(preprocessed_data) > 0

        match preprocessed_data[0]:
            case pathlib.Path():
                return LazyPhlowerDataset(
                    input_settings=self._model_setting.inputs,
                    label_settings=self._model_setting.labels,
                    field_settings=self._model_setting.fields,
                    directories=preprocessed_data,
                    decrypt_key=decrypt_key,
                    allow_no_y_data=True,
                )
            case dict():
                return OnMemoryPhlowerDataSet(
                    loaded_data=preprocessed_data,
                    input_settings=self._model_setting.inputs,
                    label_settings=self._model_setting.labels,
                    field_settings=self._model_setting.fields,
                    decrypt_key=decrypt_key,
                    allow_no_y_data=True,
                )
            case _:
                raise ValueError(
                    "Unexpected preprocessed data is found. "
                    f"{preprocessed_data=}"
                )

    def _predict(
        self, data_loader: DataLoader, return_only_prediction: bool = False
    ) -> Iterator[PhlowerPredictionResult]:
        with self._predict_context_manager():
            for idx, batch in enumerate(data_loader):
                state = CalculationState(
                    mode="prediction",
                    current_epoch=0,
                    current_batch_iteration=idx,
                    output_directory=self._determine_debug_output_directory(),
                )

                batch: LumpedTensorData
                # HACK: Need to unbatch ?
                assert batch.n_data == 1

                self._model.eval()
                h = self._forward(batch, state=state)

                if return_only_prediction:
                    yield PhlowerPredictionResult(prediction_data=h)
                else:
                    yield PhlowerPredictionResult(
                        input_data=batch.x_data,
                        prediction_data=h,
                        answer_data=batch.y_data,
                    )

    def _predict_with_inverse(
        self, data_loader: DataLoader, return_only_prediction: bool = False
    ) -> Iterator[PhlowerInverseScaledPredictionResult]:
        _pred_key_map = _DictKeyValueFlipper(
            self._determine_prediction_key_map()
        )
        _label_key_map = _DictKeyValueFlipper(self._determine_label_key_map())

        with self._predict_context_manager():
            for idx, batch in enumerate(data_loader):
                state = CalculationState(
                    mode="prediction",
                    current_epoch=0,
                    current_batch_iteration=idx,
                    output_directory=self._determine_debug_output_directory(),
                )

                batch: LumpedTensorData
                self._model.eval()
                h = self._forward(batch, state=state)

                h = h.to_phlower_arrays_dict()
                _logger.info("Finished prediction")

                _logger.info("Start inverse scaling")
                # for inverse scaling, change name temporary
                h = _pred_key_map.forward_flip(h)
                preds = self._scalers.inverse_transform(
                    h, raise_missing_message=True
                )
                preds = {k: v.to_numpy() for k, v in preds.items()}

                if return_only_prediction:
                    yield PhlowerInverseScaledPredictionResult(
                        prediction_data=preds
                    )
                else:
                    assert batch.n_data == 1, (
                        "Batch size must be 1 for prediction "
                        "when inverse scaling is performed."
                    )
                    assert isinstance(data_loader.dataset, IPhlowerDataset)

                    x_data = self._scalers.inverse_transform(
                        data_loader.dataset.get_members(0, "input"),
                        raise_missing_message=False,
                    )
                    x_data = {k: v.to_numpy() for k, v in x_data.items()}

                    answer_data = self._scalers.inverse_transform(
                        _label_key_map.forward_flip(
                            batch.y_data.to_phlower_arrays_dict()
                        ),
                        raise_missing_message=True,
                    )
                    answer_data = {
                        k: v.to_numpy() for k, v in answer_data.items()
                    }
                    yield PhlowerInverseScaledPredictionResult(
                        prediction_data=preds,
                        input_data=x_data,
                        answer_data=answer_data,
                    )

    def _forward(
        self, batch: LumpedTensorData, state: CalculationState
    ) -> IPhlowerTensorCollections:
        if self._rollout is not None:
            return self._rollout.run(self._model, batch, state=state)

        batch = self._noise_scaler.apply(batch, add_noise=False)
        helper = SlidingWindowHelper(
            batch, self._predict_setting.time_series_sliding
        )
        h = self._autocast.run(_batch_forward, self._model, helper, state=state)
        return self._noise_scaler.remove_training_scaling(h)

    def _determine_debug_output_directory(self) -> pathlib.Path:
        return (
            self._model_directory.path
            / f"debug_predictions/{now_datetime_string()}"
        )


class _DictKeyValueFlipper:
    def __init__(self, forward_key_map: dict[str, str]):
        self._key_forward_map = forward_key_map
        self._key_backward_map = {v: k for k, v in forward_key_map.items()}

    def forward_flip(
        self, data: dict[str, IPhlowerArray]
    ) -> dict[str, IPhlowerArray]:
        return {self._key_forward_map[k]: v for k, v in data.items()}

    def backward_flip(
        self, data: dict[str, IPhlowerArray]
    ) -> dict[str, IPhlowerArray]:
        return {self._key_backward_map[k]: v for k, v in data.items()}


def _load_saved_setting(
    model_directory: PhlowerDirectory,
    file_basename: str,
    decrypt_key: bytes | None = None,
) -> PhlowerSetting:
    yaml_file = model_directory.find_yaml_file(file_base_name=file_basename)
    setting = PhlowerSetting.read_yaml(yaml_file, decrypt_key=decrypt_key)
    if setting.model is None:
        raise ValueError(f"model setting is not found in {yaml_file.file_path}")
    return setting


def _load_model(
    model_setting: PhlowerModelSetting,
    model_directory: PhlowerDirectory,
    selection_mode: str,
    device: str | None = None,
    target_epoch: int | None = None,
    decrypt_key: bytes | None = None,
) -> PhlowerGroupModule:
    _model = PhlowerGroupModule.from_setting(model_setting.network)
    _model.load_checkpoint_file(
        checkpoint_file=select_snapshot_file(
            model_directory, selection_mode, target_epoch=target_epoch
        ),
        map_location=device,
        decrypt_key=decrypt_key,
    )
    if device is not None:
        _model.to(device)
    return _model


def _batch_forward(
    model: PhlowerGroupModule,
    helper: SlidingWindowHelper,
    *,
    state: CalculationState | None = None,
) -> IPhlowerTensorCollections:
    predicted: list[IPhlowerTensorCollections] = []
    for _slided_batch in helper:
        h = model.forward(
            _slided_batch.x_data,
            field_data=_slided_batch.field_data,
            state=state,
        )
        predicted.append(h)

    if isinstance(model, PhlowerGroupModule):
        # When the model is DistributedDataParallel,
        # finalize_debug cannnot be called.
        model.finalize_debug()

    return merge_slided_outputs(predicted)
