import os
import pathlib
import random
import shutil

import numpy as np
import torch
from phlower_tensor import phlower_tensor
from phlower_tensor.collections import phlower_tensor_collection

from phlower.nn import TransolverAttention

ARTIFACTS_PATH = pathlib.Path(__file__).parent / "artifacts"


class TransolverPrediction:
    params = [
        [([8, 16, 8], 4, 6), ([5, 12, 3], 3, 10)],
        [True, False],
    ]
    param_names = ["model_config", "learnable_temperature"]

    def setup(
        self,
        model_config: tuple[list[int], int, int],
        learnable_temperature: bool,
    ) -> None:
        random.seed(0)
        np.random.seed(0)
        torch.random.manual_seed(0)

        commit = os.environ.get("ASV_COMMIT") or "local"
        nodes, heads, slice_num = model_config
        node_sizes = "_".join(map(str, nodes))
        name = (
            f"nodes_{node_sizes}_heads_{heads}_slice_{slice_num}"
            f"_temp_{learnable_temperature}"
        )
        self.save_path = ARTIFACTS_PATH / commit / name
        if self.save_path.exists():
            shutil.rmtree(self.save_path)
        self.save_path.mkdir(parents=True)

    def track_prediction_mean(
        self,
        model_config: tuple[list[int], int, int],
        learnable_temperature: bool,
    ) -> float:
        nodes, heads, slice_num = model_config
        model = TransolverAttention(
            nodes=nodes,
            heads=heads,
            slice_num=slice_num,
            learnable_temperature=learnable_temperature,
        ).double()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_()
        x = torch.rand(40, nodes[0], dtype=torch.float64, requires_grad=True)

        value = model.forward(
            phlower_tensor_collection({"input": phlower_tensor(x)})
        ).to_tensor()
        assert torch.isfinite(value).all()
        assert (value != 0).any()

        grads = torch.autograd.grad(value.sum(), [x, *model.parameters()])
        for grad in grads:
            assert torch.isfinite(grad).all()
            assert (grad != 0).any()

        save_path: pathlib.Path = self.save_path
        np.save(save_path / "value.npy", value.detach().numpy())

        for i, grad in enumerate(grads):
            np.save(save_path / f"grad_{i}.npy", grad.detach().numpy())

        # asv only allows to return a single value,
        # so we return the mean of the predictions
        return np.mean(value.detach().numpy()).item()
