from phlower.settings._interface import (
    IPhlowerLayerParameters,
    IReadOnlyReferenceGroupSetting,
)
from phlower.settings._module_settings._accessor_setting import AccessorSetting
from phlower.settings._module_settings._activation_setting import (
    ActivationSetting,
)
from phlower.settings._module_settings._concatenator_setting import (
    ConcatenatorSetting,
)
from phlower.settings._module_settings._conjugate_gradient_solver_setting import (  # noqa: E501
    ConjugateGradientSolverSetting,
)
from phlower.settings._module_settings._contraction_setting import (
    ContractionSetting,
)
from phlower.settings._module_settings._deepsets_setting import DeepSetsSetting
from phlower.settings._module_settings._dirichlet_setting import (
    DirichletSetting,
)
from phlower.settings._module_settings._edge_difference_setting import (
    EdgeDifferenceSetting,
)
from phlower.settings._module_settings._edge_gather_setting import (
    EdgeGatherSetting,
)
from phlower.settings._module_settings._edge_to_node_sum_setting import (
    EdgeToNodeSumSetting,
)
from phlower.settings._module_settings._einsum_setting import EinsumSetting
from phlower.settings._module_settings._en_equivariant_mlp_setting import (
    EnEquivariantMLPSetting,
)
from phlower.settings._module_settings._en_equivariant_tcn_setting import (
    EnEquivariantTCNSetting,
)
from phlower.settings._module_settings._fixed_norm_setting import (
    FixedNormSetting,
)
from phlower.settings._module_settings._gcn_setting import GCNSetting
from phlower.settings._module_settings._graph_laplacian_setting import (
    GraphLaplacianSetting,
)
from phlower.settings._module_settings._identity_setting import IdentitySetting
from phlower.settings._module_settings._isogcn_setting import IsoGCNSetting
from phlower.settings._module_settings._layer_norm_setting import (
    LayerNormSetting,
)
from phlower.settings._module_settings._layer_scaler_setting import (
    LayerScalerSetting,
    LayerScalingMethod,
)
from phlower.settings._module_settings._mean_constrained_sigmoid_setting import (  # noqa: E501
    MeanConstrainedSigmoidSetting,
)
from phlower.settings._module_settings._mlp_setting import MLPSetting
from phlower.settings._module_settings._nan_to_num_setting import (
    NaNToNumSetting,
)
from phlower.settings._module_settings._nodal_expand_setting import (
    NodalExpandSetting,
)
from phlower.settings._module_settings._pinv_mlp_setting import PInvMLPSetting
from phlower.settings._module_settings._pooling_setting import PoolingSetting
from phlower.settings._module_settings._proportional_setting import (
    ProportionalSetting,
)
from phlower.settings._module_settings._rearrange_setting import (
    RearrangeSetting,
)
from phlower.settings._module_settings._reducer_setting import ReducerSetting
from phlower.settings._module_settings._residual_setting import ResidualSetting
from phlower.settings._module_settings._rotary_phases_setting import (
    RotaryPhasesSetting,
)
from phlower.settings._module_settings._share_setting import ShareSetting
from phlower.settings._module_settings._similarity_equivariant_mlp_setting import (  # noqa: E501
    SimilarityEquivariantMLPSetting,
)
from phlower.settings._module_settings._sine_cosine_features_setting import (
    SineCosineFeaturesSetting,
)
from phlower.settings._module_settings._slip_setting import SlipSetting
from phlower.settings._module_settings._spmm_setting import SPMMSetting
from phlower.settings._module_settings._tcn_setting import TCNSetting
from phlower.settings._module_settings._time_series_to_features_setting import (
    TimeSeriesToFeaturesSetting,
)
from phlower.settings._module_settings._transolver_attention_setting import (
    TransolverAttentionSetting,
)
from phlower.settings._module_settings._vertex_concatenate_setting import (
    VertexConcatenateSetting,
)

_layer_settings: list[type[IPhlowerLayerParameters]] = [
    AccessorSetting,
    ActivationSetting,
    ConcatenatorSetting,
    ConjugateGradientSolverSetting,
    MeanConstrainedSigmoidSetting,
    ContractionSetting,
    DeepSetsSetting,
    DirichletSetting,
    EdgeDifferenceSetting,
    EdgeGatherSetting,
    EdgeToNodeSumSetting,
    EinsumSetting,
    EnEquivariantMLPSetting,
    EnEquivariantTCNSetting,
    FixedNormSetting,
    GCNSetting,
    GraphLaplacianSetting,
    IdentitySetting,
    IsoGCNSetting,
    LayerNormSetting,
    LayerScalerSetting,
    MLPSetting,
    NaNToNumSetting,
    NodalExpandSetting,
    PInvMLPSetting,
    PoolingSetting,
    ProportionalSetting,
    RearrangeSetting,
    ReducerSetting,
    ResidualSetting,
    RotaryPhasesSetting,
    SPMMSetting,
    ShareSetting,
    SimilarityEquivariantMLPSetting,
    SineCosineFeaturesSetting,
    SlipSetting,
    TCNSetting,
    TimeSeriesToFeaturesSetting,
    TransolverAttentionSetting,
    VertexConcatenateSetting,
]
