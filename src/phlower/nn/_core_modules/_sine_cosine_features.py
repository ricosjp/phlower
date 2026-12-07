from __future__ import annotations

from typing import Self

import torch
from phlower_tensor import ISimulationField, PhlowerTensor
from phlower_tensor.collections import IPhlowerTensorCollections
from torch import nn
from torch.nn.functional import pad

from phlower.nn._functionals import (
    position_angles,
    select_float_dtype,
    validate_token_matrix,
)
from phlower.nn._interface_module import (
    IPhlowerCoreModule,
    IReadonlyReferenceGroup,
)
from phlower.settings._module_settings import SineCosineFeaturesSetting


class SineCosineFeatures(nn.Module, IPhlowerCoreModule):
    """Generate fixed-width sine and cosine features from coordinates.

    Each coordinate axis contributes its sine features followed by its
    cosine features. The module concatenates the features in coordinate
    order and pads unused channels with zeros. Coordinates must be
    dimensionless when physical dimensions are specified.

    Parameters
    ----------
    axes : int
        Number of coordinate components per position.
    width : int
        Output feature width. At least two channels per coordinate axis
        are required for one sine and cosine pair.
    max_wavelength : float
        Scale for the geometric wavelength schedule.
    float_type : str | None, optional
        Computation and output dtype: float16, bfloat16, float32, or
        float64. None preserves the input dtype without casting.

    Examples
    --------
    >>> features = SineCosineFeatures(axes=3, width=48, max_wavelength=10000)
    """

    @classmethod
    def from_setting(cls, setting: SineCosineFeaturesSetting) -> Self:
        """Create features from resolved coordinate and feature widths."""
        assert setting.nodes is not None
        axes, width = setting.nodes
        return cls(
            axes=axes,
            width=width,
            max_wavelength=setting.max_wavelength,
            float_type=setting.float_type,
        )

    @classmethod
    def get_nn_name(cls) -> str:
        """Return the module name used in YAML."""
        return "SineCosineFeatures"

    @classmethod
    def need_reference(cls) -> bool:
        return False

    def get_reference_name(self) -> str | None:
        return None

    def resolve(
        self, *, parent: IReadonlyReferenceGroup | None = None, **kwargs
    ) -> None: ...

    def __init__(
        self,
        axes: int,
        width: int,
        max_wavelength: float,
        float_type: str | None = None,
    ) -> None:
        super().__init__()
        self._axes = axes
        self._per_axis = width // (2 * axes)
        if self._per_axis == 0:
            raise ValueError("Position encoding needs a frequency per axis")
        self._max_wavelength = max_wavelength
        self._float_type = select_float_dtype(float_type)
        self._padding = width % (2 * axes)

    def forward(
        self,
        data: IPhlowerTensorCollections,
        *,
        field_data: ISimulationField | None = None,
        **kwargs,
    ) -> PhlowerTensor:
        """Encode positions as fixed-width feature vectors.

        Parameters
        ----------
        data : IPhlowerTensorCollections
            A single dense floating-point matrix of shape
            ``[n_positions, axes]``.

        Returns
        -------
        PhlowerTensor
            Positional embeddings with shape ``[n_positions, width]`` in
            the same row order as the input positions.
        """
        positions = data.unique_item()
        validate_token_matrix(positions)
        if positions.shape[-1] != self._axes:
            raise ValueError(f"Expected {self._axes} position coordinates")
        if self._float_type is not None:
            positions = positions.to(dtype=self._float_type)
        angles = position_angles(
            positions, self._per_axis, self._max_wavelength
        )
        features = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        features = features.reshape(
            (features.shape[0], features.shape[1] * features.shape[2])
        )
        return pad(features, (0, self._padding))
