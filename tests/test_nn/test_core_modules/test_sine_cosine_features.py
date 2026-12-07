import math

import numpy as np
import pytest
import torch
from phlower_tensor import phlower_tensor
from phlower_tensor.collections import phlower_tensor_collection
from phlower_tensor.functionals import to_batch, unbatch
from phlower_tensor.utils.exceptions import DimensionIncompatibleError

from phlower.nn import SineCosineFeatures, get_module
from phlower.settings import ModuleSetting
from tests.test_nn._module_reference import sine_cosine


def test__requires_a_frequency_per_axis() -> None:
    with pytest.raises(ValueError, match="frequency per axis"):
        SineCosineFeatures(axes=2, width=3, max_wavelength=10000)


def test__sine_cosine_features_pad_unused_channels() -> None:
    model = SineCosineFeatures(axes=2, width=5, max_wavelength=16.0)
    positions = phlower_tensor(
        torch.tensor([[0.0, 0.0], [math.pi / 2, -math.pi / 2]])
    )

    features = model(phlower_tensor_collection({"positions": positions}))

    expected = torch.tensor(
        [[0.0, 1.0, 0.0, 1.0, 0.0], [1.0, 0.0, -1.0, 0.0, 0.0]]
    )
    torch.testing.assert_close(features.to_tensor(), expected)


@pytest.mark.parametrize(
    "n_tokens, axes, width, max_wavelength",
    [
        (0, 3, 8, 10000.0),
        (1, 1, 8, 16.0),
        (11, 2, 30, 1000.0),
        (53, 3, 48, 10000.0),
        (128, 3, 192, 400.0),
    ],
)
def test__sine_cosine_features_matches_numpy(
    n_tokens: int, axes: int, width: int, max_wavelength: float
) -> None:
    positions = np.random.default_rng(17).uniform(-5, 5, (n_tokens, axes))
    model = SineCosineFeatures(axes, width, max_wavelength)
    features = model(
        phlower_tensor_collection({"positions": phlower_tensor(positions)})
    )

    np.testing.assert_allclose(
        features.to_numpy(),
        sine_cosine(positions, width, max_wavelength),
        atol=1e-6,
        rtol=1e-6,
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
    model = SineCosineFeatures(
        axes=3, width=17, max_wavelength=1000, float_type=float_type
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
    weights = torch.arange(1, 18, dtype=torch.float32)
    leaves = [sample.to_tensor() for sample in samples]
    batched_gradients = torch.autograd.grad(
        (output.to_tensor() * weights).sum(), leaves
    )
    separate_gradients = torch.autograd.grad(
        sum((result.to_tensor() * weights).sum() for result in separate), leaves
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
        name="POSITION_FEATURES",
        nn_type="SineCosineFeatures",
        input_keys=["positions"],
        nn_parameters={
            "nodes": [-1, 17],
            "width": 17,
            "max_wavelength": 100,
            "float_type": float_type,
        },
    )
    setting.resolve({"positions": 3})
    assert get_module("SineCosineFeatures") is SineCosineFeatures
    reloaded = ModuleSetting(**setting.model_dump())
    model = get_module(reloaded.nn_type).from_setting(reloaded.nn_parameters)
    positions = np.array([[2.0, -3.0, 4.0]])

    output = model(
        phlower_tensor_collection({"positions": phlower_tensor(positions)})
    )

    expected_dtype = getattr(torch, float_type) if float_type else torch.float64
    assert output.dtype == expected_dtype
    torch.testing.assert_close(
        output.to_tensor(),
        torch.tensor(sine_cosine(positions, 17, 100), dtype=expected_dtype),
    )


@pytest.mark.parametrize(
    "shape, dtype, message",
    [
        ((2, 3), torch.int64, "dense floating point"),
        ((2, 3, 1), torch.float32, "dense floating point"),
        ((2, 2), torch.float32, "Expected 3 position coordinates"),
    ],
)
def test__rejects_incompatible_coordinates(
    shape: tuple[int, ...], dtype: torch.dtype, message: str
) -> None:
    model = SineCosineFeatures(axes=3, width=8, max_wavelength=10000)
    data = phlower_tensor_collection(
        {"positions": phlower_tensor(torch.ones(shape, dtype=dtype))}
    )

    with pytest.raises(ValueError, match=message):
        model(data)


@pytest.mark.parametrize("dimension", [{"L": 1}, {"T": -2}])
@pytest.mark.parametrize("float_type", [None, "float32", "float64"])
def test__rejects_dimensioned_coordinates(
    dimension: dict[str, int], float_type: str | None
) -> None:
    model = SineCosineFeatures(
        axes=3, width=8, max_wavelength=10000, float_type=float_type
    )
    positions = phlower_tensor(
        torch.ones(2, 3, dtype=torch.float64), dimension=dimension
    )

    with pytest.raises(DimensionIncompatibleError, match="dimensionless"):
        model(phlower_tensor_collection({"positions": positions}))
