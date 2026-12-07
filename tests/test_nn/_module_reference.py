"""NumPy reference computations for module tests."""

import numpy as np
import torch
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def linear(values: FloatArray, layer: torch.nn.Linear) -> FloatArray:
    assert layer.bias is not None
    return (
        values @ layer.weight.detach().numpy().T + layer.bias.detach().numpy()
    )


def coordinate_angles(
    positions: FloatArray, pairs: int, max_wavelength: float
) -> FloatArray:
    wavelengths = np.geomspace(
        1.0, max_wavelength, num=pairs // positions.shape[1], endpoint=False
    )
    return positions[..., None] / wavelengths


def sine_cosine(
    positions: FloatArray, width: int, max_wavelength: float
) -> FloatArray:
    angles = coordinate_angles(positions, width // 2, max_wavelength)
    encoded = np.concatenate((np.sin(angles), np.cos(angles)), axis=-1)
    encoded = encoded.reshape(
        len(positions), positions.shape[1] * encoded.shape[-1]
    )
    result = np.zeros((len(positions), width))
    result[:, : encoded.shape[1]] = encoded
    return result
