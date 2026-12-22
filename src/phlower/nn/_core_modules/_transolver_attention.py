from __future__ import annotations

from typing import Self

import torch
from phlower_tensor import ISimulationField, PhlowerTensor
from phlower_tensor.collections import IPhlowerTensorCollections
from phlower_tensor.functionals import (
    from_batch_node_feature,
    to_batch_node_feature,
    unbatch,
)

from phlower.nn._core_modules._utils import LinearInitSetting
from phlower.nn._interface_module import (
    IPhlowerCoreModule,
    IReadonlyReferenceGroup,
)
from phlower.settings._module_settings import TransolverAttentionSetting
from phlower.utils import get_logger

_logger = get_logger(__name__)


class TransolverAttention(IPhlowerCoreModule, torch.nn.Module):
    """TransolverAttention is a neural network module that performs
    physics-attention on the input tensor, as used in Transolver.

    It performs attention in three steps:
    1. Slice: Project features into physics-aware/slice tokens.
    2. Attention: Compute attention among physics-aware/slice tokens.
    3. Deslice: Project physics-aware/slice tokens back to original space.

    It is implemented as in Transolver-3 with the optimized computations.

    Refs:

    - Transolver: https://arxiv.org/abs/2402.02366
    - Transolver-3: https://arxiv.org/abs/2602.04940

    Parameters
    ----------
    nodes: list[int]
        List of feature dimension sizes (The last value of tensor shape).
        [input_dim, inner_dim, output_dim]
    heads: int
        Number of attention heads. Default is 8.
    slice_num: int
        Number of slice tokens. Default is 32.
    dropout: float
        Dropout rate. Default is 0.0.
    learnable_temperature: bool
        If True (default), the slice-softmax temperature is a per-head
        learnable parameter, as in the original Transolver.
        If False, a fixed divisor is used instead (see temperature).
    temperature: float | None
        Fixed slice-softmax divisor used when learnable_temperature is
        False. Default is None, which means sqrt(inner_dim // heads).
    linear_init: LinearInitSetting | None
        Optional initializer for all the linear layers. Default is None,
        which keeps the PyTorch defaults with an orthogonal slice
        projection.
    unbatch_key: str | None
        Key of the unbatch operation.

    Examples
    --------
    >>> attention = TransolverAttention(
    ...     nodes=[256, 256, 256],
    ...     heads=8,
    ...     slice_num=32,
    ...     dropout=0.0,
    ... )
    >>> attention(data)
    """

    @classmethod
    def from_setting(cls, setting: TransolverAttentionSetting) -> Self:
        """Create TransolverAttention from setting object

        Args:
            setting (TransolverAttentionSetting): setting object

        Returns:
            Self: TransolverAttention
        """
        return cls(**setting.__dict__)

    @classmethod
    def get_nn_name(cls) -> str:
        """Return name of TransolverAttention

        Returns:
            str: name
        """
        return "TransolverAttention"

    @classmethod
    def need_reference(cls) -> bool:
        return False

    def __init__(
        self,
        nodes: list[int],
        heads: int = 8,
        slice_num: int = 32,
        dropout: float = 0.0,
        learnable_temperature: bool = True,
        temperature: float | None = None,
        linear_init: LinearInitSetting | None = None,
        unbatch_key: str | None = None,
    ):
        super().__init__()

        self._nodes = nodes
        self._heads = heads
        self._slice_num = slice_num
        self._dropout_rate = dropout
        self._reference_batch_name = unbatch_key

        in_dim, inner_dim, out_dim = nodes
        assert inner_dim % heads == 0
        dim_head = inner_dim // heads

        # Temperature parameter for slicing
        self._learnable_temperature = learnable_temperature
        if learnable_temperature:
            if temperature is not None:
                raise ValueError(
                    "temperature (fixed divisor) cannot be set when "
                    "learnable_temperature is True."
                )
            self._temperature = torch.nn.Parameter(
                torch.ones([1, heads, 1, 1]) * 0.5
            )
        else:
            self._temperature = (
                temperature if temperature is not None else dim_head**0.5
            )

        # Projections of the points: the key and slice projections are
        # fused in _slice_logits, the value projection acts on the slice sums
        self._to_k_x = torch.nn.Linear(in_dim, inner_dim)
        self._to_v_x = torch.nn.Linear(in_dim, inner_dim)
        self._to_slice_weights = torch.nn.Linear(dim_head, slice_num)

        # Projections for slice tokens
        self._to_q_s = torch.nn.Linear(dim_head, dim_head, bias=False)
        self._to_k_s = torch.nn.Linear(dim_head, dim_head, bias=False)
        self._to_v_s = torch.nn.Linear(dim_head, dim_head, bias=False)

        # Output projection
        self._to_out = torch.nn.Sequential(
            torch.nn.Linear(inner_dim, out_dim),
            torch.nn.Dropout(dropout),
        )

        self._initialize_weights(linear_init)

    def _initialize_weights(self, linear_init: LinearInitSetting | None):
        if linear_init is None:
            torch.nn.init.orthogonal_(self._to_slice_weights.weight)
            return

        for layer in self.modules():
            if isinstance(layer, torch.nn.Linear):
                linear_init.apply(layer)

    def resolve(
        self, *, parent: IReadonlyReferenceGroup | None = None, **kwards
    ) -> None: ...

    def get_reference_name(self) -> str | None:
        return None

    def forward(
        self,
        data: IPhlowerTensorCollections,
        *,
        field_data: ISimulationField | None = None,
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
        x = data.unique_item()
        node_dim = x.shape_pattern.nodes_dim
        unbatched_x = self._unbatch(x, field_data=field_data)
        if len(unbatched_x) == 1:
            # torch.cat would copy the output even for one sample
            return self._forward(unbatched_x[0])
        return torch.cat([self._forward(x) for x in unbatched_x], dim=node_dim)

    def _unbatch(
        self, x: PhlowerTensor, field_data: ISimulationField | None
    ) -> list[PhlowerTensor]:
        if (field_data is None) or (self._reference_batch_name is None):
            _logger.debug(
                "batch info is not passed to TransolverAttention. "
                "Unbatch operation is skipped."
            )
            return [x]

        return unbatch(
            x,
            n_nodes=field_data.get_batched_n_nodes(self._reference_batch_name),
        )

    def _forward(self, x_ph: PhlowerTensor) -> PhlowerTensor:
        x, restore_info = to_batch_node_feature(x_ph)

        ### (1) Slice
        # Soft-assign each point to slices
        slice_weights = torch.nn.functional.softmax(
            self._slice_logits(x), dim=-1
        )  # B N H S (S = slice_num)

        weighted_sum, weight_sum = self._aggregate(x, slice_weights)
        slice_token = weighted_sum / (weight_sum.unsqueeze(-1) + 1e-5)

        ### (2) Attention among slice tokens
        q_s = self._to_q_s(slice_token)
        k_s = self._to_k_s(slice_token)
        v_s = self._to_v_s(slice_token)

        out_slice_token = torch.nn.functional.scaled_dot_product_attention(
            q_s,
            k_s,
            v_s,
            dropout_p=self._dropout_rate if self.training else 0.0,
        )

        ### (3) Deslice
        # The output projection is applied to the S slice tokens before the
        # weighted sum over the slices, rather than to the N points:
        # W concat_h(sum_s w_hs z_hs) + b = sum_h sum_s w_hs (W_h z_hs) + b
        linear, dropout = self._to_out
        out_slice_token = torch.einsum(
            "bhsf,ohf->bhso",
            out_slice_token,
            linear.weight.unflatten(1, (self._heads, -1)),
        )
        # The bias is added inside the product, which keeps the output in
        # the autocast dtype.
        out_x = torch.baddbmm(
            linear.bias, slice_weights.flatten(2), out_slice_token.flatten(1, 2)
        )
        out_x = dropout(out_x)

        out_x_ph = from_batch_node_feature(out_x, restore_info)
        return out_x_ph

    def _per_head(self, parameter: torch.Tensor) -> torch.Tensor:
        """(inner_dim, ...) -> (heads, inner_dim // heads, ...)"""
        return parameter.unflatten(0, (self._heads, -1))

    def _slice_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Logits of the slices divided by the temperature,
        (B, N, C) -> (B, N, H, S).

        The key projection, the slice projection and the temperature are
        fused into one small matrix per head, applied to the points in one
        product:
        (W_s (W_k x + b_k) + b_s) / t = (W_s W_k / t) x + (W_s b_k + b_s) / t
        Computations are done in float32 (or float64) even under autocast:
        the softmax over the slices amplifies the rounding of lower-precision
        logits into noise from point to point.
        """
        temperature = self._temperature
        if self._learnable_temperature:
            temperature = torch.clamp(temperature, min=0.1).view(-1, 1, 1)
        slice_weight = self._to_slice_weights.weight  # S F
        dtype = torch.promote_types(x.dtype, torch.float32)
        with torch.autocast(x.device.type, enabled=False):
            weight = slice_weight @ self._per_head(self._to_k_x.weight)  # H S C
            bias = (
                self._per_head(self._to_k_x.bias) @ slice_weight.T
                + self._to_slice_weights.bias
            ).unsqueeze(-1)  # H S 1
            logits = torch.nn.functional.linear(
                x.to(dtype),
                (weight / temperature).flatten(0, 1).to(dtype),
                (bias / temperature).flatten().to(dtype),
            )
        return logits.unflatten(-1, (self._heads, self._slice_num))

    def _aggregate(
        self, x: torch.Tensor, slice_weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Aggregate points to slices: weighted sums of the inputs, then
        the value projection of the sums (B H S F), and the sums of the
        weights (B H S).

        The value projection is applied to the weighted sums rather than to
        the points: sum_n w_n (W x_n + b) = W (sum_n w_n x_n) + (sum_n w_n) b.
        """
        weight_sum = slice_weights.sum(1)
        weighted_x = torch.einsum("bnc,bnhs->bhsc", x, slice_weights)
        value_weight = self._per_head(self._to_v_x.weight)  # H F C
        value_bias = self._per_head(self._to_v_x.bias)  # H F
        weighted_sum = torch.einsum("bhsc,hfc->bhsf", weighted_x, value_weight)
        bias_sum = weight_sum.unsqueeze(-1) * value_bias.unsqueeze(1)
        return weighted_sum + bias_sum, weight_sum
