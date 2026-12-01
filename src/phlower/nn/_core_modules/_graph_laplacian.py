from __future__ import annotations

import torch
from phlower_tensor import ISimulationField, PhlowerTensor
from phlower_tensor.collections import IPhlowerTensorCollections
from phlower_tensor.functionals import spmm

from phlower.nn._interface_module import (
    IPhlowerCoreModule,
    IReadonlyReferenceGroup,
)
from phlower.settings._module_settings import GraphLaplacianSetting


class GraphLaplacian(IPhlowerCoreModule, torch.nn.Module):
    """GraphLaplacian applies the graph Laplacian of the support A:
    ``(L h)_i = factor * sum_j A_ij (h_j - h_i)``,
    that is ``L = factor * (A - D)`` with the degree matrix
    ``D_ii = sum_j A_ij``.

    The output is zero on a constant field, so L works as
    a high-pass filter: it removes the smooth part of h and keeps
    the variations between neighboring nodes.

    input: ([t,] n_nodes, ..., f)
    output: ([t,] n_nodes, ..., f)
    ``t`` is optional.

    Parameters
    ----------
    support_name: str
        Name of the support tensor A, of shape (n_nodes, n_nodes).
    factor: float
        Factor to multiply the Laplacian.

    Examples
    --------
    >>> graph_laplacian = GraphLaplacian(support_name="support")
    >>> graph_laplacian(data, field_data=field_data)
    """

    @classmethod
    def from_setting(cls, setting: GraphLaplacianSetting) -> GraphLaplacian:
        """Create GraphLaplacian from setting object

        Args:
            setting (GraphLaplacianSetting): setting object

        Returns:
            GraphLaplacian: GraphLaplacian object
        """
        return GraphLaplacian(**setting.__dict__)

    @classmethod
    def get_nn_name(cls) -> str:
        """Return neural network name

        Returns:
            str: name
        """
        return "GraphLaplacian"

    @classmethod
    def need_reference(cls) -> bool:
        return False

    def __init__(
        self,
        support_name: str,
        factor: float = 1.0,
        nodes: list[int] | None = None,
    ) -> None:
        super().__init__()

        self._support_name = support_name
        self._factor = factor
        self._nodes = nodes

    def resolve(
        self, *, parent: IReadonlyReferenceGroup | None = None, **kwards
    ) -> None: ...

    def get_reference_name(self) -> str | None:
        return None

    def forward(
        self,
        data: IPhlowerTensorCollections,
        *,
        field_data: ISimulationField,
        **kwards,
    ) -> PhlowerTensor:
        """forward function which overloads torch.nn.Module

        Args:
            data: IPhlowerTensorCollections
                data which receives from predecessors
            field_data: ISimulationField | None
                Constant information through training or prediction

        Returns:
            PhlowerTensor: Tensor object
        """
        support = field_data[self._support_name]  # (n_nodes, n_nodes)
        if support.shape[0] != support.shape[1]:
            raise ValueError(
                "GraphLaplacian needs a square support. "
                f"support: {tuple(support.shape)}"
            )

        h = data.unique_item()
        if h.is_voxel:
            raise ValueError("GraphLaplacian does not support voxel tensors.")

        a_h = spmm(support, h)

        # D_ii = sum_j A_ij, broadcast along the node axis of h
        row_sums = torch.sparse.sum(support.to_tensor(), dim=1).to_dense()
        shape = [1] * h.to_tensor().dim()
        shape[h.shape_pattern.nodes_dim] = -1
        c_h = PhlowerTensor.from_pattern(
            h.to_tensor() * row_sums.view(shape),
            dimension_tensor=a_h.dimension,
            pattern=h.shape_pattern,
        )
        return (a_h - c_h) * self._factor
