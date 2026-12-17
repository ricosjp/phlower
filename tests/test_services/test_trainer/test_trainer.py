import math
import pathlib
import random
import shutil
from collections.abc import Callable
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
import torch.multiprocessing as mp
import yaml
from phlower_tensor import phlower_tensor
from phlower_tensor.collections import phlower_tensor_collection

from phlower.data import LumpedTensorData
from phlower.io import (
    PhlowerDirectory,
    PhlowerYamlFile,
    select_snapshot_file,
)
from phlower.services.predictor import PhlowerPredictor
from phlower.services.preprocessing import PhlowerScalingService
from phlower.services.trainer import PhlowerTrainer
from phlower.services.trainer._dataloader_helper import prepare_datasets
from phlower.services.trainer._runners import EvaluationRunner, TrainingRunner
from phlower.services.trainer._runners._trainer import _BatchStepRunner
from phlower.services.utils import ForwardAutocast
from phlower.settings import PhlowerSetting
from phlower.settings._trainer_setting import (
    ParallelSetting,
    TrainerInitializerSetting,
)
from phlower.testing import assert_hash_equal
from phlower.utils.exceptions import (
    PhlowerHandlerStopTraining,
    PhlowerRestartTrainingCompletedError,
)
from phlower.utils.typing import AfterEvaluationOutput, IPhlowerHandler

_OUTPUT_DIR = pathlib.Path(__file__).parent / "_out"
_OUTPUT_PRETRAINED_DIR = pathlib.Path(__file__).parent / "_out_pretrained"
_OUTPUT_NAN_DIR = pathlib.Path(__file__).parent / "_out_nan"
_OUTPUT_SLIDING_DIR = pathlib.Path(__file__).parent / "_out_time_series"
_OUTPUT_NOISE_DIR = pathlib.Path(__file__).parent / "_out_noise"
_SETTINGS_DIR = pathlib.Path(__file__).parent / "data"


def _initialize_tmp_output_directory(output_dir: pathlib.Path):
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir()

    with (output_dir / ".gitignore").open("w") as fw:
        fw.write("*")


def create_sample_preprocessed_data(output_base_dir: pathlib.Path):
    random.seed(11)
    np.random.seed(11)
    _initialize_tmp_output_directory(output_base_dir)

    base_preprocessed_dir = output_base_dir / "preprocessed"
    base_preprocessed_dir.mkdir()

    n_cases = 4
    dtype = np.float32
    for i in range(n_cases):
        n_nodes = 100 * (i + 1)
        preprocessed_dir = base_preprocessed_dir / f"case_{i}"
        preprocessed_dir.mkdir(exist_ok=True)

        nodal_initial_u = np.random.rand(n_nodes, 3, 1)
        np.save(
            preprocessed_dir / "nodal_initial_u.npy",
            nodal_initial_u.astype(dtype),
        )

        nodal_last_u = np.random.rand(n_nodes, 3, 1)
        np.save(
            preprocessed_dir / "nodal_last_u.npy", nodal_last_u.astype(dtype)
        )

        n_time_series = 5
        nodal_last_ts_u = np.random.rand(n_time_series, n_nodes, 3, 1)
        np.save(
            preprocessed_dir / "nodal_last_ts_u.npy",
            nodal_last_ts_u.astype(dtype),
        )

        nodal_initial_p = np.random.rand(n_nodes, 1)
        np.save(
            preprocessed_dir / "nodal_initial_p.npy",
            nodal_initial_p.astype(dtype),
        )
        nodal_last_p = np.random.rand(n_nodes, 1)
        np.save(
            preprocessed_dir / "nodal_last_p.npy", nodal_last_p.astype(dtype)
        )

        nodal_mask = np.zeros((n_nodes, 1))
        nodal_mask[: n_nodes // 2] = 1.0
        np.save(preprocessed_dir / "nodal_mask.npy", nodal_mask.astype(dtype))

        rng = np.random.default_rng()
        nodal_nadj = sp.random(n_nodes, n_nodes, density=0.1, random_state=rng)
        sp.save_npz(
            preprocessed_dir / "nodal_nadj", nodal_nadj.tocoo().astype(dtype)
        )

        nodal_nadj = sp.random(n_nodes, n_nodes, density=0.1, random_state=rng)
        sp.save_npz(
            preprocessed_dir / "nodal_nadj0", nodal_nadj.tocoo().astype(dtype)
        )

        (preprocessed_dir / "preprocessed").touch()


@pytest.fixture(scope="module")
def prepare_sample_preprocessed_files():
    create_sample_preprocessed_data(_OUTPUT_DIR)


@pytest.fixture(scope="module")
def prepare_sample_preprocessed_files_with_nan_values():
    create_sample_preprocessed_data(_OUTPUT_NAN_DIR)

    u_file = _OUTPUT_NAN_DIR / "preprocessed/case_0/nodal_initial_u.npy"
    assert u_file.exists()
    u = np.load(u_file)
    u[0] = np.nan
    np.save(u_file, u)


@pytest.fixture()
def simple_training(prepare_sample_preprocessed_files: None) -> float:
    phlower_path = PhlowerDirectory(_OUTPUT_DIR)

    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train.yml")

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_DIR / "model"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    loss = trainer.train(
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
        output_directory=output_directory,
    )
    return loss


@pytest.fixture()
def simple_pretrained_training(simple_training: float) -> float:
    phlower_path = PhlowerDirectory(_OUTPUT_DIR)
    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train_pretrained.yml")
    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_PRETRAINED_DIR / "model"
    _initialize_tmp_output_directory(_OUTPUT_PRETRAINED_DIR)

    loss = trainer.train(
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
        output_directory=output_directory,
    )
    return loss


def test__simple_training_without_validation_dataset(
    prepare_sample_preprocessed_files: None,
):
    phlower_path = PhlowerDirectory(_OUTPUT_DIR)

    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train.yml")

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_DIR / "model_wo_validation"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    _ = trainer.train(
        train_directories=preprocessed_directories,
        output_directory=output_directory,
    )


def test__training_in_bfloat16_mixed_precision(
    prepare_sample_preprocessed_files: None,
):
    phlower_path = PhlowerDirectory(_OUTPUT_DIR)
    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )
    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train.yml")
    training = setting.training.model_copy(
        update={"autocast_dtype": "bfloat16"}
    )
    setting = setting.model_copy(update={"training": training})

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_DIR / "model_bfloat16"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    with mock.patch.object(
        ForwardAutocast, "run", autospec=True, side_effect=ForwardAutocast.run
    ) as run:
        loss = trainer.train(
            train_directories=preprocessed_directories,
            validation_directories=preprocessed_directories,
            output_directory=output_directory,
        )

    assert np.isfinite(loss)
    # Training and validation forwards
    assert run.call_count > 0
    assert {call.args[0]._dtype for call in run.call_args_list} == {
        torch.bfloat16
    }


def test__training_with_multiple_batch_size(
    prepare_sample_preprocessed_files: None,
):
    phlower_path = PhlowerDirectory(_OUTPUT_DIR)
    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train_batch_size.yml")
    assert setting.training.batch_size > 1

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_DIR / "model_batch_size"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    loss = trainer.train(
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
        output_directory=output_directory,
    )
    assert loss > 0.0


@pytest.fixture
def perform_restart() -> Callable[[int | None], None]:
    def restart_training(
        n_epoch: int | None = None,
        restart_directory: pathlib.Path | None = None,
    ):
        restart_directory = restart_directory or _OUTPUT_DIR / "model"

        # -- To reproduce stopped situation,
        # we forcefully overwrite the setting yaml
        with open(restart_directory / "model.yml") as fr:
            content = yaml.load(fr, Loader=yaml.SafeLoader)

        if n_epoch is not None:
            # NOTE: overwrite n_epoch to restart
            content["training"]["n_epoch"] = n_epoch

        with open(restart_directory / "model.yml", "w") as fw:
            yaml.safe_dump(content, fw)
        # --

        trainer = PhlowerTrainer.restart_from(restart_directory)

        phlower_path = PhlowerDirectory(_OUTPUT_DIR)
        preprocessed_directories = list(
            phlower_path.find_directory(
                required_filename="preprocessed", recursive=True
            )
        )
        trainer.train(
            output_directory=restart_directory,
            train_directories=preprocessed_directories,
            validation_directories=preprocessed_directories,
        )

    return restart_training


def test__not_allowed_restart_when_all_epoch_is_finished(
    simple_training: float,
    perform_restart: Callable[[int | None], None],
):
    with pytest.raises(PhlowerRestartTrainingCompletedError):
        perform_restart()


def test__last_epoch_is_update_after_restart(
    simple_training: float,
    perform_restart: Callable[[int | None], None],
):
    last_snapshot = select_snapshot_file(_OUTPUT_DIR / "model", "latest")
    assert last_snapshot.file_path.name.startswith("snapshot_epoch_9")

    n_epoch = 12
    perform_restart(n_epoch)

    last_snapshot = select_snapshot_file(_OUTPUT_DIR / "model", "latest")
    assert last_snapshot.file_path.name.startswith(
        f"snapshot_epoch_{n_epoch - 1}"
    )

    # check log.csv
    df = pd.read_csv(
        _OUTPUT_DIR / "model/log.csv",
        header=0,
        index_col=None,
        skipinitialspace=True,
    )

    assert max(df.loc[:, "epoch"]) == n_epoch - 1

    # check elapsed_time increases monotonically
    _prev = 0.0
    for v in df.loc[:, "elapsed_time"]:
        assert v > _prev
        _prev = v


def test__not_recursive_load_restart_setting(
    simple_training: float,
):
    dummy_reference_directory = _OUTPUT_DIR / "dummy_model"
    if dummy_reference_directory.exists():
        shutil.rmtree(dummy_reference_directory)
    shutil.copytree(_OUTPUT_DIR / "model", dummy_reference_directory)

    with open(_SETTINGS_DIR / "train.yml") as fr:
        content = yaml.load(fr, Loader=yaml.SafeLoader)
    content["training"]["n_epoch"] = 15
    content["training"]["initializer_setting"] = {
        "type_name": "restart",
        "reference_directory": "dummy",
    }
    PhlowerYamlFile.save(
        dummy_reference_directory,
        "model",
        content,
        allow_overwrite=True,
    )

    with mock.patch.object(
        PhlowerTrainer,
        "restart_from",
        wraps=PhlowerTrainer.restart_from,
    ) as mocked_reinit:
        _ = PhlowerTrainer.restart_from(dummy_reference_directory)

        assert mocked_reinit.call_count == 1


@pytest.fixture
def clean_directories():
    output_directory = _OUTPUT_DIR / "base_model"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    output_directory = _OUTPUT_DIR / "pretrained_model"
    if output_directory.exists():
        shutil.rmtree(output_directory)


def test__starting_pretrained_state(clean_directories: None):
    # base model
    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train.yml")
    trainer = PhlowerTrainer.from_setting(setting)

    phlower_path = PhlowerDirectory(_OUTPUT_DIR)
    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )
    trainer.train(
        output_directory=(_OUTPUT_DIR / "base_model"),
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
    )

    # start from pretrained state
    trainer = PhlowerTrainer.from_setting(setting)
    trainer.load_pretrained(_OUTPUT_DIR / "base_model", "best")
    trainer.train(
        output_directory=(_OUTPUT_DIR / "pretrained_model"),
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
    )

    # check log.csv
    df = pd.read_csv(
        _OUTPUT_DIR / "base_model/log.csv",
        header=0,
        index_col=None,
        skipinitialspace=True,
    )

    # assert losses are not same with original ones.
    df_org = pd.read_csv(
        _OUTPUT_DIR / "pretrained_model/log.csv",
        header=0,
        index_col=None,
        skipinitialspace=True,
    )
    assert len(df) == len(df_org)
    pretrained_losses = df.loc[:, "validation_loss"].to_numpy()
    org_losses = df_org.loc[:, "validation_loss"].to_numpy()

    with pytest.raises(AssertionError):
        np.testing.assert_array_almost_equal(pretrained_losses, org_losses)


def test__faster_training_with_on_memory_dataset(
    simple_training: float,
    prepare_sample_preprocessed_files: None,
) -> float:
    phlower_path = PhlowerDirectory(_OUTPUT_DIR)

    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train_on_memory.yml")

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_DIR / "model_on_memory"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    _ = trainer.train(
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
        output_directory=output_directory,
    )

    # load lazy_load csv
    df_lazy = pd.read_csv(
        _OUTPUT_DIR / "model/log.csv",
        header=0,
        index_col=None,
        skipinitialspace=True,
    )
    lazy_time = df_lazy.loc[:, "elapsed_time"].to_numpy().max()

    df = pd.read_csv(
        output_directory / "log.csv",
        header=0,
        index_col=None,
        skipinitialspace=True,
    )
    on_memory_time = df.loc[:, "elapsed_time"].to_numpy().max()

    assert lazy_time > on_memory_time


@pytest.mark.parametrize(
    "name, allow_overwrite, success",
    [
        ("EarlyStopping", True, True),
        ("EarlyStopping", False, False),
        ("DummyHandler", True, True),
        ("DummyHandler", False, True),
    ],
)
def test__attach_hanlder(
    name: str,
    allow_overwrite: bool,
    success: bool,
):
    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train.yml")
    trainer = PhlowerTrainer.from_setting(setting)

    mocked = mock.Mock(spec=IPhlowerHandler)

    if success:
        trainer.attach_handler(name, mocked, allow_overwrite=allow_overwrite)
        assert name in trainer._handlers._handlers
    else:
        with pytest.raises(ValueError) as ex:
            trainer.attach_handler(
                name, mocked, allow_overwrite=allow_overwrite
            )
        assert str(ex.value) == f"Handler named {name} is already attached."


def test__evaluate_using_context_manager(
    prepare_sample_preprocessed_files: None,
):
    # This test reproduce the issue
    # that context manager for evaluation is not properly set
    phlower_path = PhlowerDirectory(_OUTPUT_DIR)

    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train.yml")

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_DIR / "model"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    with mock.patch.object(
        trainer._evaluation_runner, "_determine_context_manager"
    ) as mocked:
        mocked.side_effect = lambda: torch.inference_mode
        _ = trainer.train(
            train_directories=preprocessed_directories,
            validation_directories=preprocessed_directories,
            output_directory=output_directory,
        )
    assert mocked.call_count > 0


# region Test for dumped details in training log


def simple_training_with_yaml(
    setting: PhlowerSetting, output_directory: pathlib.Path
):
    phlower_path = PhlowerDirectory(_OUTPUT_DIR)

    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    trainer = PhlowerTrainer.from_setting(setting)
    if output_directory.exists():
        shutil.rmtree(output_directory)

    _ = trainer.train(
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
        output_directory=output_directory,
    )


@pytest.mark.parametrize(
    "yaml_file, output_directory",
    [
        (
            _SETTINGS_DIR / "train_for_multiple_targets.yml",
            _OUTPUT_DIR / "model_for_multiple_targets",
        ),
        (
            _SETTINGS_DIR / "train_for_multiple_targets_with_weights.yml",
            _OUTPUT_DIR / "model_for_multiple_targets_with_weights",
        ),
        (
            _SETTINGS_DIR / "train_for_multiple_targets_not_evaluating.yml",
            _OUTPUT_DIR / "model_for_multiple_targets_not_evaluating",
        ),
        (
            _SETTINGS_DIR / "train_for_masked_loss.yml",
            _OUTPUT_DIR / "model_for_masked_loss",
        ),
    ],
)
def test__dumped_details_training_log(
    yaml_file: pathlib.Path,
    output_directory: pathlib.Path,
    prepare_sample_preprocessed_files: None,
):
    setting = PhlowerSetting.read_yaml(yaml_file)

    simple_training_with_yaml(setting, output_directory=output_directory)

    log_csv = output_directory / "log.csv"
    assert log_csv.exists()
    df = pd.read_csv(
        log_csv,
        header=0,
        index_col=None,
        skipinitialspace=True,
    )

    train_loss = df.loc[:, "train_loss"].to_numpy()
    train_loss_details = df.filter(regex=r"^details_tr")

    # check train loss details
    loss_weights = {
        v.name: v.weight for v in setting.training.loss_setting.losses
    }
    weights = {
        name: loss_weights[name.removeprefix("details_tr/")]
        for name in train_loss_details.columns
    }

    _details = np.stack(
        [train_loss_details.loc[:, k].to_numpy() * weights[k] for k in weights],
        axis=1,
    )
    np.testing.assert_array_almost_equal(
        train_loss, np.sum(_details, axis=1), decimal=5
    )

    # check validation loss
    validation_loss = df.loc[:, "validation_loss"].to_numpy()
    validation_loss_details = df.filter(regex=r"^details_val")
    weights = {
        name: loss_weights[name.removeprefix("details_val/")]
        for name in validation_loss_details.columns
    }

    _vl_details = np.stack(
        [
            validation_loss_details.loc[:, k].to_numpy() * weights[k]
            for k in weights
        ],
        axis=1,
    )
    np.testing.assert_array_almost_equal(
        validation_loss, np.sum(_vl_details, axis=1), decimal=5
    )


# endregion


def test__train_with_raise_nan_detected(
    prepare_sample_preprocessed_files_with_nan_values: None,
):
    phlower_path = PhlowerDirectory(_OUTPUT_NAN_DIR)
    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(
        _SETTINGS_DIR / "handlers/raise_nan_detected_error.yml"
    )

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_DIR / "model_w_nan"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    with pytest.raises(PhlowerHandlerStopTraining):
        trainer.train(
            train_directories=preprocessed_directories,
            validation_directories=preprocessed_directories,
            output_directory=output_directory,
        )


def test__run_inplace_operation_with_inference_mode(
    prepare_sample_preprocessed_files: None,
):
    # This test checks if inplace operation works without error
    # If torch.inference_mode() is called after DataLoader,
    # this test fails.

    phlower_path = PhlowerDirectory(_OUTPUT_DIR)

    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train_inplace.yml")

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_DIR / "model_w_inplace"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    _ = trainer.train(
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
        output_directory=output_directory,
    )


# region: test for time series sliding window


@pytest.fixture(scope="module")
def prepare_time_sliding_sample_preprocessed_files():
    output_base_dir = _OUTPUT_SLIDING_DIR
    random.seed(11)
    np.random.seed(11)
    _initialize_tmp_output_directory(output_base_dir)

    base_preprocessed_dir = output_base_dir / "preprocessed"
    base_preprocessed_dir.mkdir()

    n_cases = 3
    n_time_series = 10
    dtype = np.float32
    for i in range(n_cases):
        n_nodes = 100 * (i + 1)
        preprocessed_dir = base_preprocessed_dir / f"case_{i}"
        preprocessed_dir.mkdir(exist_ok=True)

        nodal_initial_u = np.random.rand(n_time_series, n_nodes, 3, 1)
        np.save(
            preprocessed_dir / "nodal_time_series_u.npy",
            nodal_initial_u.astype(dtype),
        )

        nodal_u = np.random.rand(n_time_series, n_nodes, 3, 1)
        np.save(preprocessed_dir / "nodal_u.npy", nodal_u.astype(dtype))

        (preprocessed_dir / "preprocessed").touch()


def test__train_with_sliding_window(
    prepare_time_sliding_sample_preprocessed_files: None,
):
    phlower_path = PhlowerDirectory(_OUTPUT_SLIDING_DIR)
    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(
        _SETTINGS_DIR / "train_for_time_series_sliding.yml"
    )

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_SLIDING_DIR / "model_sliding_window"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    trainer.train(
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
        output_directory=output_directory,
    )


def test__n_call_times_when_time_sliding(
    prepare_time_sliding_sample_preprocessed_files: None,
):
    phlower_path = PhlowerDirectory(_OUTPUT_SLIDING_DIR)
    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(
        _SETTINGS_DIR / "train_for_time_series_sliding.yml"
    )

    # --- check the setting
    n_time_series = 10
    n_offset = 2
    n_size = 3
    n_stride = 1
    # ----

    n_data = len(preprocessed_directories)
    n_length = 1 + (n_time_series - n_offset - n_size) // n_stride
    n_expected_called = setting.training.n_epoch * n_data * n_length

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_SLIDING_DIR / "model_sliding_window"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    with mock.patch.object(_BatchStepRunner, "run") as mocked:
        mocked.side_effect = lambda x, y, z, w, state: (0.0, {})

        trainer.train(
            train_directories=preprocessed_directories,
            validation_directories=preprocessed_directories,
            output_directory=output_directory,
        )
        assert mocked.call_count == n_expected_called


def _read_window_samples_setting(lazy_load: bool = False) -> PhlowerSetting:
    setting = PhlowerSetting.read_yaml(
        _SETTINGS_DIR / "train_for_window_samples.yml"
    )
    return setting.model_copy(
        update={
            "training": setting.training.model_copy(
                update={"lazy_load": lazy_load}
            )
        }
    )


@pytest.mark.parametrize("lazy_load", [True, False])
def test__train_with_windows_as_samples(
    prepare_time_sliding_sample_preprocessed_files: None,
    lazy_load: bool,
):
    phlower_path = PhlowerDirectory(_OUTPUT_SLIDING_DIR)
    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = _read_window_samples_setting(lazy_load)

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_SLIDING_DIR / "model_window_samples"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    loss = trainer.train(
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
        output_directory=output_directory,
    )

    assert np.isfinite(loss)


def test__train_with_windows_as_samples_and_validation_in_sequence(
    prepare_time_sliding_sample_preprocessed_files: None,
):
    phlower_path = PhlowerDirectory(_OUTPUT_SLIDING_DIR)
    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = _read_window_samples_setting()
    sliding = setting.training.time_series_sliding
    # The training data is evaluated every epoch: its windows must not
    # be cut again by the validation windows in sequence.
    sliding = sliding.model_copy(
        update={
            "validation_window_settings": (
                sliding.training_window_settings.model_copy(
                    update={"treat_as_samples": False}
                )
            )
        }
    )
    setting = setting.model_copy(
        update={
            "training": setting.training.model_copy(
                update={"time_series_sliding": sliding}
            )
        }
    )
    assert setting.training.evaluation_for_training

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_SLIDING_DIR / "model_window_samples"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    loss = trainer.train(
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
        output_directory=output_directory,
    )

    assert np.isfinite(loss)


def test__n_call_times_when_windows_are_samples(
    prepare_time_sliding_sample_preprocessed_files: None,
):
    phlower_path = PhlowerDirectory(_OUTPUT_SLIDING_DIR)
    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = _read_window_samples_setting()

    # --- check the setting
    n_time_series = 10
    n_offset = 2
    n_size = 3
    n_stride = 1
    # ----

    n_samples = len(preprocessed_directories) * (
        1 + (n_time_series - n_offset - n_size) // n_stride
    )
    n_expected_called = setting.training.n_epoch * math.ceil(
        n_samples / setting.training.batch_size
    )

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_SLIDING_DIR / "model_window_samples"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    with mock.patch.object(_BatchStepRunner, "run") as mocked:
        mocked.side_effect = lambda x, y, z, w, state: (0.0, {})

        trainer.train(
            train_directories=preprocessed_directories,
            validation_directories=preprocessed_directories,
            output_directory=output_directory,
        )
        assert mocked.call_count == n_expected_called


@pytest.mark.parametrize("lazy_load", [True, False])
def test__windows_are_samples_only_for_training(
    prepare_time_sliding_sample_preprocessed_files: None,
    lazy_load: bool,
):
    phlower_path = PhlowerDirectory(_OUTPUT_SLIDING_DIR)
    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = _read_window_samples_setting(lazy_load)
    train_dataset, validation_dataset = prepare_datasets(
        setting, preprocessed_directories, preprocessed_directories
    )

    # 10 time steps, offset 2, size 3, stride 1 -> 6 windows
    assert len(train_dataset) == 6 * len(preprocessed_directories)
    assert len(validation_dataset) == len(preprocessed_directories)


# endregion


# region: test for training noise

_NOISE_N_TIMES = 5


@pytest.fixture(scope="module")
def prepare_noise_sample_preprocessed_files() -> None:
    _initialize_tmp_output_directory(_OUTPUT_NOISE_DIR)

    interim_directories = []
    for i, n_nodes in enumerate([10, 20]):
        interim_dir = _OUTPUT_NOISE_DIR / f"interim/case_{i}"
        interim_dir.mkdir(parents=True)
        u = np.random.randn(_NOISE_N_TIMES, n_nodes, 2).astype(np.float32)
        np.save(interim_dir / "nodal_u.npy", u)
        np.save(interim_dir / "nodal_du.npy", u[1:] - u[:-1])
        mask = np.zeros((n_nodes, 1), dtype=np.float32)
        mask[: n_nodes // 2] = 1.0
        np.save(interim_dir / "nodal_mask.npy", mask)
        interim_directories.append(interim_dir)

    scaling = PhlowerScalingService.from_yaml(
        _SETTINGS_DIR / "train_with_noise.yml"
    )
    scaling.fit_transform_all(
        interim_data_directories=interim_directories,
        output_base_directory=_OUTPUT_NOISE_DIR / "preprocessed",
        max_process=1,
    )


def _noise_preprocessed_directories() -> list[pathlib.Path]:
    phlower_path = PhlowerDirectory(_OUTPUT_NOISE_DIR / "preprocessed")
    return sorted(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )


def _read_fitted_noise_setting() -> PhlowerSetting:
    """Setting with the scalers fitted by the fixture."""
    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train_with_noise.yml")
    fitted = PhlowerSetting.read_yaml(
        _OUTPUT_NOISE_DIR / "preprocessed/preprocess.yml"
    )
    return setting.model_copy(update={"scaling": fitted.scaling})


@pytest.fixture(scope="module")
def noise_training(
    prepare_noise_sample_preprocessed_files: None,
) -> tuple[float, pathlib.Path]:
    preprocessed_directories = _noise_preprocessed_directories()
    output_directory = _OUTPUT_NOISE_DIR / "model"

    loss = PhlowerTrainer.from_setting(_read_fitted_noise_setting()).train(
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
        output_directory=output_directory,
    )
    return loss, output_directory


def test__train_and_predict_with_noise(
    noise_training: tuple[float, pathlib.Path],
):
    loss, output_directory = noise_training
    assert np.isfinite(loss)

    # The fraction of the noisy entries is saved with the model
    saved = PhlowerSetting.read_yaml(
        PhlowerYamlFile(output_directory / "model.yml")
    )
    assert saved.training.noise[0].fraction == 0.5

    setting = _read_fitted_noise_setting()
    predictor = PhlowerPredictor(
        model_directory=output_directory,
        predict_setting=setting.prediction,
        scaling_setting=setting,
    )
    result = next(
        predictor.predict(
            _noise_preprocessed_directories()[:1],
            perform_inverse_scaling=True,
        )
    )
    assert result.prediction_data["nodal_du"].shape == (
        _NOISE_N_TIMES - 1,
        10,
        2,
    )


def test__overwrite_fraction_set_in_setting(
    prepare_noise_sample_preprocessed_files: None,
):
    setting = _read_fitted_noise_setting()
    noise = [
        v.model_copy(update={"fraction": 0.25}) for v in setting.training.noise
    ]
    setting = setting.model_copy(
        update={
            "training": setting.training.model_copy(update={"noise": noise})
        }
    )
    trainer = PhlowerTrainer.from_setting(setting)

    trainer._overwrite_setting(_noise_preprocessed_directories())

    assert trainer._setting.training.noise[0].fraction == 0.5


def test__raise_error_when_scaling_is_not_fitted(
    prepare_noise_sample_preprocessed_files: None,
):
    preprocessed_directories = _noise_preprocessed_directories()
    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train_with_noise.yml")

    output_directory = _OUTPUT_NOISE_DIR / "model_not_fitted"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    with pytest.raises(ValueError, match="is not fitted"):
        PhlowerTrainer.from_setting(setting).train(
            train_directories=preprocessed_directories,
            validation_directories=preprocessed_directories,
            output_directory=output_directory,
        )


def test__predictor_needs_scaling_for_model_trained_with_noise(
    noise_training: tuple[float, pathlib.Path],
):
    _, output_directory = noise_training

    with pytest.raises(ValueError, match="Noise needs the scaling setting"):
        PhlowerPredictor(
            model_directory=output_directory,
            predict_setting=_read_fitted_noise_setting().prediction,
        )


# endregion


# region: test for parallel training


@pytest.fixture(scope="module")
def simple_distributed_parallel_training(
    prepare_sample_preprocessed_files: None,
) -> pathlib.Path:
    phlower_path = PhlowerDirectory(_OUTPUT_DIR / "preprocessed")

    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train_ddp_gloo.yml")

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_DIR / "model_ddp_gloo"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    world_size = setting.training.parallel_setting.world_size
    mp.spawn(
        trainer.train_ddp,
        args=(
            world_size,
            output_directory,
            preprocessed_directories,
            preprocessed_directories,
        ),
        nprocs=world_size,
        join=True,
    )
    assert (output_directory / "log.csv").exists()
    return output_directory


def test__ddp_training_loss(
    simple_distributed_parallel_training: pathlib.Path,
):
    output_directory = simple_distributed_parallel_training

    df = pd.read_csv(
        output_directory / "log.csv", skipinitialspace=True, header=0
    )
    first_loss = df.loc[0, "train_loss"]
    last_loss = df.loc[df.index[-1], "train_loss"]
    assert first_loss > last_loss


def test__start_pretrained_training_after_dpp_training(
    prepare_sample_preprocessed_files: None,
    simple_distributed_parallel_training: pathlib.Path,
) -> None:
    ddp_output_dir = simple_distributed_parallel_training
    phlower_path = PhlowerDirectory(_OUTPUT_DIR / "preprocessed")

    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train_ddp_gloo.yml")
    setting = setting.model_copy(
        update={
            "training": setting.training.model_copy(
                update={
                    "initializer_setting": TrainerInitializerSetting(
                        type_name="pretrained",
                        reference_directory=ddp_output_dir,
                    ),
                }
            )
        }
    )
    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_DIR / "pretrained_ddp_model"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    world_size = setting.training.parallel_setting.world_size
    mp.spawn(
        trainer.train_ddp,
        args=(
            world_size,
            output_directory,
            preprocessed_directories,
            preprocessed_directories,
        ),
        nprocs=world_size,
        join=True,
    )

    df_pretrained = pd.read_csv(
        output_directory / "log.csv", skipinitialspace=True, header=0
    )
    df_ddp = pd.read_csv(
        ddp_output_dir / "log.csv", skipinitialspace=True, header=0
    )

    assert (
        df_pretrained.loc[:, "validation_loss"].min()
        < df_ddp.loc[:, "validation_loss"].min()
    )


@mock.patch("torch.cuda.is_available")
@mock.patch("torch.cuda.device_count")
def test__detect_insufficient_gpus(
    mocked: mock.MagicMock, mocked_env: mock.MagicMock
):
    mocked_env.return_value = True
    mocked.return_value = 2

    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train_ddp_gloo.yml")
    setting = setting.model_copy(
        update={
            "training": setting.training.model_copy(
                update={
                    "device": "cuda:0",
                    "parallel_setting": ParallelSetting(
                        **{
                            "is_active": True,
                            "parallel_type": "DDP",
                            "world_size": 1000,
                        }
                    ),
                }
            )
        }
    )

    with pytest.raises(ValueError, match="is larger than available gpus"):
        PhlowerTrainer.from_setting(setting)


@mock.patch("torch.cuda.is_available")
@mock.patch("torch.cuda.device_count")
@mock.patch("phlower.services.trainer._trainer.determine_max_process")
def test__detect_insufficient_cpus(
    mocked_cpu: mock.MagicMock,
    mocked_gpu: mock.MagicMock,
    mocked_env: mock.MagicMock,
):
    mocked_env.return_value = True
    mocked_cpu.return_value = 10
    mocked_gpu.return_value = 20

    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / "train_ddp_gloo.yml")
    setting = setting.model_copy(
        update={
            "training": setting.training.model_copy(
                update={
                    "device": "cuda:0",
                    "parallel_setting": ParallelSetting(
                        **{
                            "is_active": True,
                            "parallel_type": "DDP",
                            "world_size": 15,
                        }
                    ),
                }
            )
        }
    )

    with pytest.raises(ValueError, match="is larger than available processes"):
        PhlowerTrainer.from_setting(setting)


# endregion


# region tests for debug features


@pytest.mark.parametrize("yaml_file", ["train_mlp_dump.yml"])
def test__dump_en_route_tensors(
    yaml_file: str, prepare_sample_preprocessed_files: None
):
    phlower_path = PhlowerDirectory(_OUTPUT_DIR)

    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(_SETTINGS_DIR / yaml_file)
    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_DIR / yaml_file.split(".")[0]
    if output_directory.exists():
        shutil.rmtree(output_directory)

    _ = trainer.train(
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
        output_directory=output_directory,
    )

    en_route_dir = output_directory / "en_route_tensors"
    assert en_route_dir.exists()

    epoch_size = setting.training.n_epoch
    batch_size = len(preprocessed_directories)

    epochs_dirs = list(en_route_dir.glob("epoch=*"))
    assert len(epochs_dirs) == epoch_size

    n_time_series = setting.model.network.time_series_length

    for epoch_dir in epochs_dirs:
        batch_dirs = list(epoch_dir.glob("batch_idx=*"))
        assert len(batch_dirs) == batch_size

        for batch_dir in batch_dirs:
            assert (
                len(list(batch_dir.glob("**/nodal_last_ts_u.npy")))
                == n_time_series
            )
            assert (
                len(list(batch_dir.glob("**/nodal_last_ts_u_grad_output.npy")))
                == n_time_series
            )


# endregion


def test_simple_training_with_updating_yaml(
    prepare_sample_preprocessed_files: None,
):
    phlower_path = PhlowerDirectory(_OUTPUT_DIR)

    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )

    setting = PhlowerSetting.read_yaml(
        _SETTINGS_DIR / "train_update_field_data.yml"
    )

    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_DIR / "model_field_overwrite"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    _ = trainer.train(
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
        output_directory=output_directory,
    )


def test__get_same_pth_when_restart(
    simple_training: float,
    perform_restart: Callable[[int | None], None],
):
    before_snapshot = select_snapshot_file(_OUTPUT_DIR / "model", "latest")

    restart_directory = _OUTPUT_DIR / "restart_model"
    # This is for getting the initialized weight in trainer
    with mock.patch.object(TrainingRunner, "run"):
        with mock.patch.object(
            EvaluationRunner,
            "run",
            return_value=AfterEvaluationOutput(
                epoch=10,
                train_eval_loss=0.0,
                elapsed_time=0.0,
                output_directory=restart_directory,
            ),
        ):
            perform_restart(n_epoch=11)

    before_content = before_snapshot.load(map_location="cpu")
    restart_content = select_snapshot_file(
        _OUTPUT_DIR / "model", "latest"
    ).load(map_location="cpu")

    assert restart_content["epoch"] != before_content["epoch"]

    # Check if the model state dict and optimizer state dict
    #  are the same after restart

    assert_hash_equal(
        before_content["model_state_dict"], restart_content["model_state_dict"]
    )
    assert_hash_equal(
        before_content["scheduled_optimizer"],
        restart_content["scheduled_optimizer"],
    )

    # Check if the model state dict and optimizer state dict
    #  are different from other snapshot files
    other_shapshot = select_snapshot_file(
        _OUTPUT_DIR / "model", "specified", target_epoch=5
    ).load(map_location="cpu")
    with pytest.raises(AssertionError):
        assert_hash_equal(
            other_shapshot["model_state_dict"],
            restart_content["model_state_dict"],
        )

    with pytest.raises(AssertionError):
        assert_hash_equal(
            other_shapshot["scheduled_optimizer"],
            restart_content["scheduled_optimizer"],
        )


def test__can_restart_when_original_directory_is_missing(
    simple_pretrained_training: float,
    perform_restart: Callable[[int | None], None],
):
    # Emulate the situation that the original directory is missing
    shutil.rmtree(_OUTPUT_DIR / "model")

    n_snapshots = len(
        list(
            (_OUTPUT_PRETRAINED_DIR / "model/weights").glob(
                "snapshot_epoch_*.pth"
            )
        )
    )
    assert n_snapshots == 10
    perform_restart(
        n_epoch=13, restart_directory=_OUTPUT_PRETRAINED_DIR / "model"
    )

    n_snapshots = len(
        list(
            (_OUTPUT_PRETRAINED_DIR / "model/weights").glob(
                "snapshot_epoch_*.pth"
            )
        )
    )
    assert n_snapshots == 13


@pytest.mark.parametrize(
    "yaml_file, n_desired_loss_interval",
    [
        (_SETTINGS_DIR / "train_with_gradient_accumulation.yml", 3),
        (_SETTINGS_DIR / "train_with_gradient_accumulation_and_sliding.yml", 2),
    ],
)
def test__train_with_gradient_accumulation_steps(
    yaml_file: str,
    n_desired_loss_interval: int,
    prepare_time_sliding_sample_preprocessed_files: None,
):
    phlower_path = PhlowerDirectory(_OUTPUT_SLIDING_DIR)

    preprocessed_directories = list(
        phlower_path.find_directory(
            required_filename="preprocessed", recursive=True
        )
    )[:1]  # Use only one directory for this test

    setting = PhlowerSetting.read_yaml(yaml_file)
    trainer = PhlowerTrainer.from_setting(setting)
    output_directory = _OUTPUT_SLIDING_DIR / "model_gradient_accumulation"
    if output_directory.exists():
        shutil.rmtree(output_directory)

    _ = trainer.train(
        train_directories=preprocessed_directories,
        validation_directories=preprocessed_directories,
        output_directory=output_directory,
    )

    # check log.csv
    df = pd.read_csv(
        output_directory / "log.csv",
        header=0,
        index_col=None,
        skipinitialspace=True,
    )

    # check if the loss is logged at the desired interval
    losses = df.loc[:, "train_loss"].to_numpy()

    # loss_steps = losses
    for i in range(0, len(losses), n_desired_loss_interval):
        assert np.unique(losses[i : i + n_desired_loss_interval]).size == 1


def _run_step(runner: _BatchStepRunner, n_points: int, n_edges: int) -> None:
    # Only the shapes of the batch matter: everything else is a mock.
    i = torch.arange(n_edges)
    edges = torch.stack([i % n_points, i // n_points])
    adjacency = torch.sparse_coo_tensor(
        edges, torch.ones(n_edges), (n_points, n_points)
    )
    batch = LumpedTensorData(
        x_data=phlower_tensor_collection(
            {"x": phlower_tensor(torch.rand(n_points, 3))}
        ),
        y_data=phlower_tensor_collection(
            {"y": phlower_tensor(torch.rand(n_points, 1))}
        ),
        field_data=phlower_tensor_collection(
            {"adjacency": phlower_tensor(adjacency)}
        ),
    )
    runner.run(
        tr_batch=batch,
        scheduled_optimizer=mock.MagicMock(),
        model=mock.MagicMock(),
        loss_calculator=mock.MagicMock(),
    )


def test__empty_cache_only_when_batch_shapes_change():
    runner = _BatchStepRunner(
        gradient_accumulation_steps=1, autocast=ForwardAutocast(None, "cpu")
    )

    # Pretend that a GPU is available, and record the calls to empty_cache
    with (
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch("torch.cuda.empty_cache") as empty_cache,
    ):
        for n_points, n_edges, desired_emptied in [
            (10, 20, True),  # first batch
            (10, 20, False),  # same shapes as the previous batch
            (10, 30, True),  # more edges
            (20, 30, True),  # more points
            (10, 30, True),  # fewer points
        ]:
            empty_cache.reset_mock()
            _run_step(runner, n_points, n_edges)
            assert empty_cache.called == desired_emptied
