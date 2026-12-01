import hypothesis.strategies as st
import numpy as np
import pytest
import torch
from hypothesis import given
from phlower_tensor import PhlowerTensor, phlower_tensor
from phlower_tensor.collections import phlower_tensor_collection
from phlower_tensor.functionals import to_batch

from phlower.nn import GraphLaplacian
from phlower.settings._module_settings import GraphLaplacianSetting


def _random_support(n_nodes: int) -> PhlowerTensor:
    # symmetric with self-loops and random weights, as nodal_nadj
    adjacency = np.triu(np.random.rand(n_nodes, n_nodes) > 0.5)
    adjacency = (adjacency + adjacency.T) * np.random.rand(n_nodes, n_nodes)
    adjacency = adjacency + np.eye(n_nodes)
    return phlower_tensor(
        torch.from_numpy(adjacency.astype(np.float32)).to_sparse()
    )


def _laplacian_by_loop(
    support: PhlowerTensor, h: np.ndarray, node_axis: int, factor: float
) -> np.ndarray:
    # (L h)_i = factor * sum_j A_ij (h_j - h_i)
    adjacency = support.to_tensor().to_dense().numpy()
    h = np.moveaxis(h, node_axis, 0)
    desired = np.zeros_like(h)
    for i in range(len(h)):
        for j in range(len(h)):
            desired[i] += factor * adjacency[i, j] * (h[j] - h[i])
    return np.moveaxis(desired, 0, node_axis)


def test__can_call_parameters():
    model = GraphLaplacian(support_name="support")

    # To check GraphLaplacian inherit torch.nn.Module appropriately
    _ = model.parameters()


@pytest.mark.parametrize("support_name", ["aaa", "support1"])
@given(factor=st.floats(width=32, allow_nan=False, allow_infinity=False))
def test__can_pass_parameters_via_setting(support_name: str, factor: float):
    setting = GraphLaplacianSetting(support_name=support_name, factor=factor)
    model = GraphLaplacian.from_setting(setting)

    assert model._support_name == support_name
    assert model._factor == factor


@pytest.mark.parametrize(
    "size, is_time_series, factor",
    [
        ((10, 1), False, 1.0),
        ((10, 16), False, 2.0),
        ((10, 3, 16), False, -0.5),
        ((4, 10, 1), True, 3.0),
        ((4, 10, 16), True, 1.0),
        ((4, 10, 3, 16), True, -2.0),
    ],
)
def test__laplacian(size: tuple[int], is_time_series: bool, factor: float):
    h = phlower_tensor(torch.rand(*size), is_time_series=is_time_series)
    support = _random_support(h.n_vertices())

    model = GraphLaplacian(support_name="support", factor=factor)
    actual = model(
        phlower_tensor_collection({"h": h}), field_data={"support": support}
    )

    assert actual.shape == size
    assert actual.is_time_series == is_time_series
    desired = _laplacian_by_loop(
        support, h.to_numpy(), int(is_time_series), factor
    )
    np.testing.assert_array_almost_equal(actual.to_numpy(), desired, decimal=5)


@pytest.mark.parametrize(
    "size, is_time_series",
    [((10, 4), False), ((10, 3, 4), False), ((4, 10, 3, 4), True)],
)
def test__zero_on_constant_field(size: tuple[int], is_time_series: bool):
    h = phlower_tensor(
        torch.ones(*size) * np.random.randn(), is_time_series=is_time_series
    )
    support = _random_support(h.n_vertices())

    model = GraphLaplacian(support_name="support")
    actual = model(
        phlower_tensor_collection({"h": h}), field_data={"support": support}
    )

    np.testing.assert_array_almost_equal(actual.to_numpy(), 0.0, decimal=5)


def test__batch_correct():
    # a batched support is block-diagonal, so samples must not interact
    supports = [_random_support(3), _random_support(5)]
    hs = [torch.rand(len(support), 2) for support in supports]
    batched_support, _ = to_batch(supports)

    model = GraphLaplacian(support_name="support")
    actual = model(
        phlower_tensor_collection({"h": phlower_tensor(torch.concatenate(hs))}),
        field_data={"support": batched_support},
    )

    desired = np.concatenate(
        [
            model(
                phlower_tensor_collection({"h": phlower_tensor(h)}),
                field_data={"support": support},
            ).to_numpy()
            for support, h in zip(supports, hs, strict=True)
        ]
    )
    np.testing.assert_array_almost_equal(actual.to_numpy(), desired)


def test__physical_dimension():
    h = phlower_tensor(torch.rand(10, 3), dimension={"L": 1, "T": -1})
    support = phlower_tensor(
        _random_support(10).to_tensor(), dimension={"L": -2}
    )

    model = GraphLaplacian(support_name="support")
    actual = model(
        phlower_tensor_collection({"h": h}), field_data={"support": support}
    )

    assert actual.dimension == support.dimension * h.dimension


def test__raise_error_when_support_is_not_square():
    h = phlower_tensor(torch.rand(10, 3))
    support = phlower_tensor(torch.rand(10, 6).to_sparse())

    model = GraphLaplacian(support_name="support")
    with pytest.raises(ValueError, match="GraphLaplacian needs a square"):
        model(
            phlower_tensor_collection({"h": h}),
            field_data={"support": support},
        )


def test__raise_error_when_voxel():
    h = phlower_tensor(torch.rand(2, 2, 2, 3), is_voxel=True)
    support = _random_support(8)

    model = GraphLaplacian(support_name="support")
    with pytest.raises(ValueError, match="does not support voxel"):
        model(
            phlower_tensor_collection({"h": h}),
            field_data={"support": support},
        )
