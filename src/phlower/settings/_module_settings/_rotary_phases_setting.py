from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from phlower.settings._interface import (
    IModuleSetting,
    IPhlowerLayerParameters,
    IReadOnlyReferenceGroupSetting,
)


class RotaryPhasesSetting(IPhlowerLayerParameters, BaseModel):
    """Configure phases shared by all attention heads.

    width is the token feature width. Each head uses width / heads
    channels, and each phase rotates one pair of those channels.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    nodes: list[int] | None = None
    width: PositiveInt = Field(frozen=True)
    heads: PositiveInt = Field(frozen=True)
    max_wavelength: float = Field(10000, gt=0, allow_inf_nan=False, frozen=True)
    float_type: Literal["float16", "bfloat16", "float32", "float64"] | None = (
        Field(None, frozen=True)
    )
    """Computation and output dtype; None preserves the input dtype."""

    @classmethod
    def get_nn_type(cls) -> str:
        return "RotaryPhases"

    @model_validator(mode="after")
    def _check_head_width(self) -> Self:
        if self.width % (2 * self.heads):
            raise ValueError("Width must split into heads of even width")
        return self

    def gather_input_dims(self, *input_dims: int) -> int:
        if len(input_dims) != 1:
            raise ValueError("Expected one input")
        axes = input_dims[0]
        if axes <= 0:
            raise ValueError("Expected positive input widths")
        if self.width // (2 * self.heads) < axes:
            raise ValueError("Position encoding needs a frequency per axis")
        return axes

    def get_default_nodes(self, *input_dims: int) -> list[int]:
        return [input_dims[0], self.width // (2 * self.heads)]

    def get_n_nodes(self) -> list[int] | None:
        return self.nodes

    def overwrite_nodes(self, nodes: list[int]) -> None:
        self.nodes = nodes

    @property
    def need_reference(self) -> bool:
        return False

    def get_reference(self, parent: IReadOnlyReferenceGroupSetting) -> None: ...

    def confirm(self, self_module: IModuleSetting) -> None:
        if self.nodes is None or self.nodes != self.get_default_nodes(
            self.nodes[0]
        ):
            raise ValueError(f"Inconsistent nodes for {self.get_nn_type()}")
