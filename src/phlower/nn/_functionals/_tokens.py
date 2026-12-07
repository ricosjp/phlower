import torch
from phlower_tensor import PhlowerTensor


def position_angles(
    positions: PhlowerTensor,
    per_axis: int,
    max_wavelength: float,
) -> PhlowerTensor:
    """Append an axis of angles at geometrically spaced frequencies.

    Parameters
    ----------
    positions : PhlowerTensor
        Floating-point coordinates of shape ``[n_positions, n_axes]``.
    per_axis : int
        Positive number of frequencies to apply to each coordinate axis.
    max_wavelength : float
        Positive scale for the wavelength schedule. The wavelength at
        index ``j`` is ``max_wavelength ** (j / per_axis)``.

    Returns
    -------
    PhlowerTensor
        Coordinates divided by each wavelength, with shape
        ``[n_positions, n_axes, per_axis]`` and the same dtype, device,
        and physical dimensions as ``positions``.
    """
    exponents = (
        torch.arange(per_axis, dtype=positions.dtype, device=positions.device)
        / per_axis
    )
    omega = (max_wavelength**exponents).reciprocal()
    return torch.unsqueeze(positions, -1) * omega


def validate_token_matrix(tensor: PhlowerTensor) -> None:
    """Validate a dense floating-point matrix for a steady token sequence.

    Parameters
    ----------
    tensor : PhlowerTensor
        A dense floating-point tensor of shape ``[n_tokens, n_channels]``
        without time-series or voxel axes.

    Returns
    -------
    None
        Successful validation leaves the tensor and its physical dimensions
        unchanged.

    Raises
    ------
    ValueError
        If the tensor has an unsupported shape, layout, or dtype, or is
        marked as a time series or voxel tensor.
    """
    if (
        tensor.is_time_series
        or tensor.is_voxel
        or tensor.ndim != 2
        or tensor.to_tensor().layout != torch.strided
        or not tensor.dtype.is_floating_point
    ):
        raise ValueError(
            "Expected a dense floating point [tokens, channels] tensor"
        )
