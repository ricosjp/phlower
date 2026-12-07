import numpy as np
import pytest
import torch
from phlower_tensor import PhlowerTensor, phlower_tensor

from phlower.nn._functionals import position_angles, validate_token_matrix


def test__position_angles_apply_each_frequency_to_every_axis() -> None:
    positions = phlower_tensor(
        torch.tensor([[2.0, -4.0], [0.0, 8.0]], dtype=torch.float64)
    )

    angles = position_angles(positions, per_axis=2, max_wavelength=16.0)

    expected = torch.tensor(
        [[[2.0, 0.5], [-4.0, -1.0]], [[0.0, 0.0], [8.0, 2.0]]],
        dtype=positions.dtype,
    )
    assert isinstance(angles, PhlowerTensor)
    torch.testing.assert_close(angles.to_tensor(), expected)


def test__position_angles_preserve_float64_frequency_precision() -> None:
    positions = phlower_tensor(
        torch.tensor([[0.123456789012345]], dtype=torch.float64)
    )

    angles = position_angles(positions, per_axis=7, max_wavelength=10000)

    expected = positions.to_numpy()[..., None] / np.geomspace(
        1, 10000, num=7, endpoint=False
    )
    assert angles.dtype == torch.float64
    np.testing.assert_allclose(angles.to_numpy(), expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("dimension", [None, {}, {"L": 1}])
def test__position_angles_preserve_physical_dimensions(
    dimension: dict[str, int] | None,
) -> None:
    positions = phlower_tensor(torch.ones(2, 3), dimension=dimension)

    angles = position_angles(positions, per_axis=2, max_wavelength=10000)

    assert angles.has_dimension == positions.has_dimension
    assert angles.dimension == positions.dimension


@pytest.mark.parametrize("rows", [0, 1, 11])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test__validate_token_matrix_preserves_values_and_gradients(
    rows: int, dtype: torch.dtype
) -> None:
    values = torch.ones(rows, 3, dtype=dtype, requires_grad=True)

    tensor = phlower_tensor(values, dimension={"L": 1})

    assert validate_token_matrix(tensor) is None
    assert tensor.dtype == dtype
    assert tensor.dimension.to_dict()["L"] == 1
    torch.sum(tensor).backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values))


@pytest.mark.parametrize(
    "shape, dtype, is_time_series, is_voxel, sparse",
    [
        ((2, 3), torch.int64, False, False, False),
        ((2, 3), torch.complex64, False, False, False),
        ((3,), torch.float32, False, False, False),
        ((2, 3, 4), torch.float32, False, False, False),
        ((2, 3), torch.float32, True, False, False),
        ((2, 3), torch.float32, False, True, False),
        ((2, 3), torch.float32, False, False, True),
    ],
    ids=[
        "integer",
        "complex",
        "vector",
        "rank-three",
        "time",
        "voxel",
        "sparse",
    ],
)
def test__validate_token_matrix_rejects_unsupported_inputs(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    is_time_series: bool,
    is_voxel: bool,
    sparse: bool,
) -> None:
    values = torch.ones(shape, dtype=dtype)
    if sparse:
        values = values.to_sparse()
    tensor = phlower_tensor(
        values, is_time_series=is_time_series, is_voxel=is_voxel
    )

    with pytest.raises(ValueError, match="dense floating point"):
        validate_token_matrix(tensor)


def test__validate_token_matrix_rejects_compressed_sparse_layout() -> None:
    values = torch.ones(2, 3).to_sparse_csr()
    tensor = phlower_tensor(values)

    with pytest.raises(ValueError, match="dense floating point"):
        validate_token_matrix(tensor)
