from __future__ import annotations

from logging import getLogger
from typing import Self

import torch
from phlower_tensor import ISimulationField, PhlowerTensor, phlower_tensor
from phlower_tensor.collections import IPhlowerTensorCollections

from phlower.nn._interface_module import (
    IPhlowerCoreModule,
    IReadonlyReferenceGroup,
)
from phlower.settings._module_settings import VertexConcatenateSetting

_logger = getLogger(__name__)


class VertexConcatenate(torch.nn.Module, IPhlowerCoreModule):
    """Concatenate vertex tensors in input order.

    The shape pattern determines the vertex axis. All other axes, including
    time and feature axes, must have matching sizes. In a Phlower graph,
    ``input_keys`` specifies the concatenation order.

    Parameters
    ----------
    unbatch_keys : dict[str, str] | None, optional
        Map each input key to a simulation-field reference with matching
        per-sample vertex counts. Required for sample-wise concatenation
        when multiple samples are batched along the vertex axis. Samples
        remain contiguous, with inputs in input order within each sample.
        When None, concatenate whole input tensors.
    """

    @classmethod
    def from_setting(cls, setting: VertexConcatenateSetting) -> Self:
        """Create the concatenation module for a resolved graph."""
        return cls(unbatch_keys=setting.unbatch_keys)

    def __init__(self, unbatch_keys: dict[str, str] | None = None) -> None:
        super().__init__()
        self._unbatch_keys = unbatch_keys

        if self._unbatch_keys is None:
            _logger.info(
                "Unbatch keys are not specified. "
                "Whole input tensors will be concatenated in input order."
            )

    @classmethod
    def get_nn_name(cls) -> str:
        """Return the module name used in YAML."""
        return "VertexConcatenate"

    @classmethod
    def need_reference(cls) -> bool:
        return False

    def get_reference_name(self) -> str | None:
        return None

    def resolve(
        self, *, parent: IReadonlyReferenceGroup | None = None, **kwargs
    ) -> None: ...

    def forward(
        self,
        data: IPhlowerTensorCollections,
        *,
        field_data: ISimulationField | None = None,
        **kwargs,
    ) -> PhlowerTensor:
        """Append vertices along the axis given by the input shape pattern.

        Parameters
        ----------
        data : IPhlowerTensorCollections
            Vertex tensors with the same vertex axis and matching shapes
            along the other axes.
        field_data : ISimulationField | None, optional
            Per-input batch references, required when unbatch_keys is set.

        Returns
        -------
        PhlowerTensor
            A tensor with the combined vertex count and input shape pattern.
        """
        tensors = tuple(data.values())
        if len(tensors) < 2:
            raise ValueError("Expected at least two input tensors")

        vertex_dim = tensors[0].shape_pattern.nodes_dim
        if any(
            tensor.shape_pattern.nodes_dim != vertex_dim
            for tensor in tensors[1:]
        ):
            raise ValueError("Expected all inputs to have the same vertex axis")

        if self._unbatch_keys is None:
            return torch.cat(tensors, dim=vertex_dim)

        if set(self._unbatch_keys) != set(data.keys()):
            raise ValueError("Unbatch_keys must map every input key exactly")
        if field_data is None:
            raise ValueError(
                "Unbatch keys are specified, but field data is not provided."
            )

        split_inputs = []
        for key, tensor in data.items():
            counts = field_data.get_batched_n_nodes(self._unbatch_keys[key])
            if split_inputs and len(counts) != len(split_inputs[0]):
                raise ValueError(
                    "Expected the same number of samples for all inputs"
                )
            if (
                not counts
                or any(count < 0 for count in counts)
                or sum(counts) != tensor.shape[vertex_dim]
            ):
                raise ValueError(
                    f"Batch vertex counts must match input {key!r}"
                )
            split_inputs.append(
                [
                    phlower_tensor(
                        part,
                        dimension=tensor.dimension,
                        is_time_series=tensor.is_time_series,
                        is_voxel=tensor.is_voxel,
                    )
                    for part in tensor.to_tensor().split(counts, dim=vertex_dim)
                ]
            )

        return torch.cat(
            [
                part
                for sample in zip(*split_inputs, strict=True)
                for part in sample
            ],
            dim=vertex_dim,
        )
