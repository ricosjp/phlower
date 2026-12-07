from phlower.nn._core_modules._accessor import Accessor
from phlower.nn._core_modules._activation import Activation
from phlower.nn._core_modules._concatenator import Concatenator
from phlower.nn._core_modules._conjugate_gradient_solver import (
    ConjugateGradientSolver,
)
from phlower.nn._core_modules._contraction import Contraction
from phlower.nn._core_modules._deepsets import DeepSets
from phlower.nn._core_modules._dirichlet import Dirichlet
from phlower.nn._core_modules._edge_difference import EdgeDifference
from phlower.nn._core_modules._edge_gather import EdgeGather
from phlower.nn._core_modules._edge_to_node_sum import EdgeToNodeSum
from phlower.nn._core_modules._einsum import Einsum
from phlower.nn._core_modules._en_equivariant_mlp import EnEquivariantMLP
from phlower.nn._core_modules._en_equivariant_tcn import EnEquivariantTCN
from phlower.nn._core_modules._fixed_norm import FixedNorm
from phlower.nn._core_modules._gcn import GCN
from phlower.nn._core_modules._graph_laplacian import GraphLaplacian
from phlower.nn._core_modules._identity import Identity
from phlower.nn._core_modules._iso_gcn import IsoGCN
from phlower.nn._core_modules._layer_norm import LayerNorm
from phlower.nn._core_modules._layer_scaler import LayerScaler
from phlower.nn._core_modules._mean_constrained_sigmoid import (
    MeanConstrainedSigmoid,
)
from phlower.nn._core_modules._mlp import MLP
from phlower.nn._core_modules._nan_to_num import NaNToNum
from phlower.nn._core_modules._nodal_expand import NodalExpand
from phlower.nn._core_modules._pinv_mlp import PInvMLP
from phlower.nn._core_modules._pooling import Pooling
from phlower.nn._core_modules._proportional import Proportional
from phlower.nn._core_modules._rearrange import Rearrange
from phlower.nn._core_modules._reducer import Reducer
from phlower.nn._core_modules._residual import Residual
from phlower.nn._core_modules._rotary_phases import RotaryPhases
from phlower.nn._core_modules._share import Share
from phlower.nn._core_modules._similarity_equivariant_mlp import (
    SimilarityEquivariantMLP,
)
from phlower.nn._core_modules._sine_cosine_features import SineCosineFeatures
from phlower.nn._core_modules._slip import Slip
from phlower.nn._core_modules._spmm import SPMM
from phlower.nn._core_modules._tcn import TCN
from phlower.nn._core_modules._time_series_to_features import (
    TimeSeriesToFeatures,
)
from phlower.nn._core_modules._transolver_attention import (
    TransolverAttention,
)
from phlower.nn._core_modules._vertex_concatenate import VertexConcatenate
from phlower.nn._interface_module import IPhlowerCoreModule

_all_models: list[type[IPhlowerCoreModule]] = [
    Accessor,
    Activation,
    Concatenator,
    Dirichlet,
    ConjugateGradientSolver,
    Contraction,
    DeepSets,
    EdgeDifference,
    EdgeGather,
    EdgeToNodeSum,
    EnEquivariantMLP,
    EnEquivariantTCN,
    Einsum,
    FixedNorm,
    GCN,
    GraphLaplacian,
    Identity,
    IsoGCN,
    LayerNorm,
    LayerScaler,
    MLP,
    MeanConstrainedSigmoid,
    NaNToNum,
    NodalExpand,
    PInvMLP,
    Pooling,
    Proportional,
    Rearrange,
    Reducer,
    Residual,
    RotaryPhases,
    Share,
    SimilarityEquivariantMLP,
    SineCosineFeatures,
    Slip,
    SPMM,
    TCN,
    TimeSeriesToFeatures,
    TransolverAttention,
    VertexConcatenate,
]

_name2model = {cls.get_nn_name(): cls for cls in _all_models}


def get_module(name: str) -> type[IPhlowerCoreModule]:
    return _name2model[name]


__all__ = list(_name2model.keys()) + ["get_module"]
