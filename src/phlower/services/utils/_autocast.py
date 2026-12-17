from __future__ import annotations

from collections.abc import Callable
from typing import ParamSpec

import torch
from phlower_tensor import PhlowerTensor
from phlower_tensor.collections import IPhlowerTensorCollections

from phlower.settings import PhlowerPredictorSetting, PhlowerTrainerSetting

P = ParamSpec("P")


class ForwardAutocast:
    """Mixed precision of forward passes with torch.autocast.

    Under autocast, matrix products run in the given dtype while
    parameters, gradients, optimizer state and outputs stay in float32.
    """

    @classmethod
    def from_setting(
        cls, setting: PhlowerTrainerSetting | PhlowerPredictorSetting
    ) -> ForwardAutocast:
        if isinstance(setting, PhlowerPredictorSetting):
            return cls(setting.autocast_dtype, setting.device)
        # Only the device type matters, which is the same on every rank.
        return cls(setting.autocast_dtype, setting.get_device(rank=0))

    def __init__(self, dtype: str | None, device: str | torch.device):
        self._dtype = None if dtype is None else getattr(torch, dtype)
        self._device_type = torch.device(device).type

    def run(
        self,
        forward: Callable[P, IPhlowerTensorCollections],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> IPhlowerTensorCollections:
        """forward(*args, **kwargs), in mixed precision if a dtype is set."""
        if self._dtype is None:
            return forward(*args, **kwargs)

        with torch.autocast(self._device_type, dtype=self._dtype):
            outputs = forward(*args, **kwargs)
        return outputs.apply(self._cast_autocast_dtype_to_float32)

    def _cast_autocast_dtype_to_float32(
        self, tensor: PhlowerTensor
    ) -> PhlowerTensor:
        if tensor.dtype != self._dtype:
            return tensor
        return tensor.to(dtype=torch.float32)
