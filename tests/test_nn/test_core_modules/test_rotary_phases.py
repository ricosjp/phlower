import numpy as np
import pytest
import torch
from phlower_tensor import phlower_tensor
from phlower_tensor.collections import phlower_tensor_collection
from phlower_tensor.functionals import to_batch, unbatch
from phlower_tensor.utils.exceptions import DimensionIncompatibleError

from phlower.nn import RotaryPhases, get_module
from phlower.settings import ModuleSetting
from phlower.settings._module_settings import RotaryPhasesSetting
from tests.test_nn._module_reference import coordinate_angles


def test__requires_a_frequency_per_axis() -> None:
    with pytest.raises(ValueError, match="frequency per axis"):
        RotaryPhases(axes=3, pairs=2, max_wavelength=10000)


def test__rejects_inconsistent_coordinate_count() -> None:
    model = RotaryPhases(axes=3, pairs=8, max_wavelength=10000)
    inputs = phlower_tensor_collection(
        {"positions": phlower_tensor(torch.ones(5, 2))}
    )

    with pytest.raises(ValueError, match="Expected 3 position coordinates"):
        model(inputs)


@pytest.mark.parametrize("float_type", ["int64", "complex64", "invalid"])
def test__rejects_unsupported_float_type(float_type: str) -> None:
    with pytest.raises(ValueError, match="float_type must be"):
        RotaryPhases(3, 8, 10000, float_type=float_type)


@pytest.mark.parametrize(
    "width, heads, max_wavelength, expected_phases",
    [
        (24, 2, 16.0, [2.0, 0.5, -4.0, -1.0, 6.0, 1.5]),
        (48, 3, 100.0, [2.0, 0.2, -4.0, -0.4, 6.0, 0.6, 0.0, 0.0]),
    ],
)
def test__rotary_phases_for_coordinates(
    width: int,
    heads: int,
    max_wavelength: float,
    expected_phases: list[float],
) -> None:
    setting = RotaryPhasesSetting(
        nodes=[3, len(expected_phases)],
        width=width,
        heads=heads,
        max_wavelength=max_wavelength,
    )
    model = RotaryPhases.from_setting(setting)
    positions = phlower_tensor(
        torch.tensor([[0.0, 0.0, 0.0], [2.0, -4.0, 6.0]])
    )

    result = model(phlower_tensor_collection({"position": positions}))

    expected = torch.tensor([[0.0] * len(expected_phases), expected_phases])
    torch.testing.assert_close(result.to_tensor(), expected)


@pytest.mark.parametrize(
    "n_tokens, axes, pairs, max_wavelength",
    [
        (0, 3, 8, 10000.0),
        (1, 1, 2, 16.0),
        (11, 2, 5, 1000.0),
        (53, 3, 8, 10000.0),
        (128, 3, 16, 400.0),
    ],
)
def test__rotary_phases_match_numpy(
    n_tokens: int, axes: int, pairs: int, max_wavelength: float
) -> None:
    positions = np.random.default_rng(17).uniform(-5, 5, (n_tokens, axes))
    model = RotaryPhases(axes, pairs, max_wavelength)
    phases = model(
        phlower_tensor_collection({"positions": phlower_tensor(positions)})
    )

    angles = coordinate_angles(positions, pairs, max_wavelength).reshape(
        n_tokens, axes * (pairs // axes)
    )
    expected = np.zeros((n_tokens, pairs))
    expected[:, : angles.shape[1]] = angles
    np.testing.assert_allclose(
        phases.to_numpy(), expected, atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize(
    "float_type", [None, "float16", "bfloat16", "float32", "float64"]
)
@pytest.mark.parametrize("dimension", [None, {}])
def test__multibatch_matches_separate_samples_and_gradients(
    dtype: torch.dtype,
    float_type: str | None,
    dimension: dict[str, int] | None,
) -> None:
    rng = torch.Generator().manual_seed(23)
    samples = [
        phlower_tensor(
            torch.randn(
                rows, 3, generator=rng, dtype=dtype, requires_grad=True
            ),
            dimension=dimension,
        )
        for rows in (2, 0, 5)
    ]
    batched, info = to_batch(samples)
    model = RotaryPhases(
        axes=3, pairs=8, max_wavelength=1000, float_type=float_type
    )

    output = model(phlower_tensor_collection({"positions": batched}))
    separate = [
        model(phlower_tensor_collection({"positions": sample}))
        for sample in samples
    ]
    assert output.dtype == (getattr(torch, float_type) if float_type else dtype)
    assert output.has_dimension == (dimension is not None)
    if dimension is not None:
        assert output.dimension.is_dimensionless
    for actual, expected in zip(unbatch(output, info), separate, strict=True):
        torch.testing.assert_close(
            actual.to_tensor(), expected.to_tensor(), rtol=0, atol=0
        )
    leaves = [sample.to_tensor() for sample in samples]
    batched_gradients = torch.autograd.grad(
        output.to_tensor().square().sum(), leaves
    )
    separate_gradients = torch.autograd.grad(
        sum(result.to_tensor().square().sum() for result in separate), leaves
    )
    for actual, expected in zip(
        batched_gradients, separate_gradients, strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "float_type", [None, "float16", "bfloat16", "float32", "float64"]
)
def test__constructs_registered_module_from_resolved_setting(
    float_type: str | None,
) -> None:
    setting = ModuleSetting(
        name="ROTARY_PHASES",
        nn_type="RotaryPhases",
        input_keys=["positions"],
        nn_parameters={
            "nodes": [-1, 8],
            "width": 48,
            "heads": 3,
            "max_wavelength": 100,
            "float_type": float_type,
        },
    )
    setting.resolve({"positions": 3})
    assert get_module("RotaryPhases") is RotaryPhases
    reloaded = ModuleSetting(**setting.model_dump())
    model = get_module(reloaded.nn_type).from_setting(reloaded.nn_parameters)
    positions = np.array([[2.0, -3.0, 4.0]])

    output = model(
        phlower_tensor_collection({"positions": phlower_tensor(positions)})
    )

    expected = np.pad(
        coordinate_angles(positions, 8, 100).reshape(1, 6), ((0, 0), (0, 2))
    )
    expected_dtype = getattr(torch, float_type) if float_type else torch.float64
    assert output.dtype == expected_dtype
    torch.testing.assert_close(
        output.to_tensor(), torch.tensor(expected, dtype=expected_dtype)
    )


@pytest.mark.parametrize("dimension", [{"L": 1}, {"T": -2}])
@pytest.mark.parametrize("float_type", [None, "float32", "float64"])
def test__rejects_dimensioned_coordinates(
    dimension: dict[str, int], float_type: str | None
) -> None:
    model = RotaryPhases(
        axes=3, pairs=8, max_wavelength=10000, float_type=float_type
    )
    positions = phlower_tensor(
        torch.ones(2, 3, dtype=torch.float64), dimension=dimension
    )

    with pytest.raises(DimensionIncompatibleError, match="dimensionless"):
        model(phlower_tensor_collection({"positions": positions}))
