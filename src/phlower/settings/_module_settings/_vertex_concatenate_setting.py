from pydantic import BaseModel, ConfigDict, Field

from phlower.settings._interface import (
    IModuleSetting,
    IPhlowerLayerParameters,
    IReadOnlyReferenceGroupSetting,
)


class VertexConcatenateSetting(IPhlowerLayerParameters, BaseModel):
    """Configure vertex concatenation and optional sample boundaries."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    nodes: list[int] | None = None
    unbatch_keys: dict[str, str] | None = Field(None, frozen=True)
    """Map each input key to its batch reference in the simulation field.

    References must have the same per-sample vertex counts as their inputs.
    When set, concatenate inputs within each sample before joining samples.
    When None, concatenate the entire input tensors in input order.
    """

    @classmethod
    def get_nn_type(cls) -> str:
        return "VertexConcatenate"

    def gather_input_dims(self, *input_dims: int) -> int:
        if any(width <= 0 for width in input_dims):
            raise ValueError("Expected positive input widths")
        self.check_input_dims(input_dims)
        return input_dims[0]

    def check_input_dims(self, input_dims: tuple[int, ...]) -> None:
        if len(input_dims) < 2 or len(set(input_dims)) != 1:
            raise ValueError("Expected at least two inputs with equal widths")

    def get_default_nodes(self, *input_dims: int) -> list[int]:
        width = input_dims[0]
        return [width, width]

    def get_n_nodes(self) -> list[int] | None:
        return self.nodes

    def overwrite_nodes(self, nodes: list[int]) -> None:
        self.nodes = nodes

    @property
    def need_reference(self) -> bool:
        return False

    def get_reference(self, parent: IReadOnlyReferenceGroupSetting) -> None: ...

    def confirm(self, self_module: IModuleSetting) -> None:
        if self.unbatch_keys is not None and set(self.unbatch_keys) != set(
            self_module.get_input_keys()
        ):
            raise ValueError("unbatch_keys must map every input key exactly")
        if self.nodes is None or self.nodes != self.get_default_nodes(
            self.nodes[0]
        ):
            raise ValueError(f"Inconsistent nodes for {self.get_nn_type()}")
