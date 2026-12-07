from __future__ import annotations

from typing import Self

from phlower_tensor import ISimulationField, PhlowerTensor
from phlower_tensor.collections import IPhlowerTensorCollections
from phlower_tensor.utils.exceptions import DimensionIncompatibleError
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
from phlower.settings._module_settings import RotaryPhasesSetting


class RotaryPhases(nn.Module, IPhlowerCoreModule):
    """Generate rotary phase angles from continuous coordinates.

    The module computes each phase by multiplying a coordinate by a
    frequency. Rotary position embedding (RoPE) uses these angles to rotate
    pairs of query and key features before computing attention. The
    difference between their angles brings relative position into the
    attention score.
    See `Su et al., RoFormer <https://arxiv.org/abs/2104.09864>`__.

    Each coordinate axis uses the same sequence of frequencies. The phase
    columns are grouped by coordinate axis and padded with zeros to
    ``pairs`` columns. All attention heads share the resulting phases.
    Coordinates must be dimensionless when physical dimensions are specified.

    Parameters
    ----------
    axes : int
        Number of coordinate components per position.
    pairs : int
        Number of channel pairs in one attention head.
    max_wavelength : float
        Scale for the geometric wavelength schedule.
    float_type : str | None, optional
        Computation and output dtype: float16, bfloat16, float32, or
        float64. None preserves the input dtype without casting.

    Examples
    --------
    >>> phases = RotaryPhases(axes=3, pairs=8, max_wavelength=10000)
    """

    @classmethod
    def from_setting(cls, setting: RotaryPhasesSetting) -> Self:
        """Create the module from resolved coordinate and phase widths."""
        assert setting.nodes is not None
        return cls(
            *setting.nodes,
            setting.max_wavelength,
            float_type=setting.float_type,
        )

    @classmethod
    def get_nn_name(cls) -> str:
        """Return the module name used in YAML."""
        return "RotaryPhases"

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
        pairs: int,
        max_wavelength: float,
        float_type: str | None = None,
    ) -> None:
        super().__init__()
        self._axes = axes
        self._per_axis = pairs // axes
        if self._per_axis == 0:
            raise ValueError("Position encoding needs a frequency per axis")
        self._max_wavelength = max_wavelength
        self._float_type = select_float_dtype(float_type)
        self._padding = pairs % axes

    def forward(
        self,
        data: IPhlowerTensorCollections,
        *,
        field_data: ISimulationField | None = None,
        **kwargs,
    ) -> PhlowerTensor:
        """Compute the rotary phases of the input positions.

        Parameters
        ----------
        data : IPhlowerTensorCollections
            A single dense floating-point matrix of shape
            ``[n_positions, axes]``.

        Returns
        -------
        PhlowerTensor
            Phase angles in radians with shape ``[n_positions, pairs]``.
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
        if angles.has_dimension and not angles.dimension.is_dimensionless:
            raise DimensionIncompatibleError(
                "Rotary phases require dimensionless coordinates"
            )
        angles = angles.reshape(
            (angles.shape[0], angles.shape[1] * angles.shape[2])
        )
        return pad(angles, (0, self._padding))
