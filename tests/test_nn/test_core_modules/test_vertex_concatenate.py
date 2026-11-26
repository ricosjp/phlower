import numpy as np
import pytest
import torch
from phlower_tensor import (
    GraphBatchInfo,
    SimulationField,
    phlower_array,
    phlower_dimension_tensor,
    phlower_tensor,
)
from phlower_tensor.collections import phlower_tensor_collection
from phlower_tensor.functionals import to_batch, unbatch

from phlower.data import LumpedArrayData
from phlower.data._collate_fn import PhlowerCollateFn
from phlower.nn import VertexConcatenate, get_module
from phlower.nn._phlower_module_adapter import PhlowerModuleAdapter
from phlower.settings import ModuleSetting
from phlower.settings._module_settings import VertexConcatenateSetting


@pytest.mark.parametrize(
    "surface_rows, volume_rows, width, pairs",
    [(1, 3, 8, 4), (11, 3, 24, 4), (36, 50, 64, 8)],
)
def test__concatenates_tokens_and_phases_in_input_order(
    surface_rows: int, volume_rows: int, width: int, pairs: int
) -> None:
    rng = np.random.default_rng(67)
    model = VertexConcatenate()
    for channels in (width, pairs):
        surface = rng.standard_normal(
            (surface_rows, channels), dtype=np.float32
        )
        volume = rng.standard_normal((volume_rows, channels), dtype=np.float32)
        packed = model(
            phlower_tensor_collection(
                {
                    "surface": phlower_tensor(surface),
                    "volume": phlower_tensor(volume),
                }
            )
        )

        np.testing.assert_array_equal(
            packed.to_numpy(), np.concatenate((surface, volume), axis=0)
        )


@pytest.mark.parametrize(
    "shapes, vertex_dim",
    [
        ([(2,), (3,), (1,)], 0),
        ([(3, 2, 4, 5), (1, 2, 4, 5)], 0),
        ([(4, 3, 6), (4, 2, 6)], 1),
        ([(2, 3, 2, 3, 4), (2, 1, 2, 3, 4), (2, 5, 2, 3, 4)], 1),
    ],
    ids=["scalar-per-vertex", "higher-rank", "time-series", "higher-rank-time"],
)
def test__concatenates_along_vertex_axis(
    shapes: list[tuple[int, ...]], vertex_dim: int
) -> None:
    rng = np.random.default_rng(67)
    arrays = [rng.integers(-10, 10, size=shape) for shape in shapes]
    is_time_series = vertex_dim == 1
    dimension = phlower_dimension_tensor({"L": 1, "T": -1})
    inputs = phlower_tensor_collection(
        {
            str(i): phlower_tensor(
                array, dimension=dimension, is_time_series=is_time_series
            )
            for i, array in enumerate(arrays)
        }
    )

    result = VertexConcatenate()(inputs)

    np.testing.assert_array_equal(
        result.to_numpy(), np.concatenate(arrays, axis=vertex_dim)
    )
    assert result.dtype == inputs["0"].dtype
    assert result.shape_pattern.nodes_dim == vertex_dim
    assert result.is_time_series == is_time_series
    assert result.dimension is not None
    assert result.dimension.to_dict() == dimension.to_dict()


@pytest.mark.parametrize("n_inputs", [0, 1])
def test__rejects_fewer_than_two_inputs(n_inputs: int) -> None:
    inputs = phlower_tensor_collection(
        {str(i): phlower_tensor(torch.ones(2, 3)) for i in range(n_inputs)}
    )

    with pytest.raises(ValueError, match="Expected at least two input tensors"):
        VertexConcatenate()(inputs)


def test__rejects_inputs_with_different_vertex_axes() -> None:
    values = np.zeros((2, 3, 4), dtype=np.float32)
    inputs = phlower_tensor_collection(
        {
            "steady": phlower_tensor(values),
            "transient": phlower_tensor(values, is_time_series=True),
        }
    )

    with pytest.raises(ValueError, match="same vertex axis"):
        VertexConcatenate()(inputs)


def test__vertex_concatenate_is_registered() -> None:
    assert get_module("VertexConcatenate") is VertexConcatenate


@pytest.mark.parametrize(
    "sample_rows",
    [
        [(2, 3)],
        [(2, 3), (4, 1)],
        [(1, 3, 2), (4, 2, 1), (2, 1, 5)],
        [(0, 1), (2, 0)],
    ],
    ids=["single-sample", "two-samples", "three-inputs", "empty-branches"],
)
@pytest.mark.parametrize(
    "is_time_series, rank_shape",
    [(False, ()), (False, (2, 3)), (True, ()), (True, (2, 3))],
    ids=["features", "higher-rank", "time-series", "higher-rank-time"],
)
def test__multibatch_matches_separate_samples_and_gradients(
    sample_rows: list[tuple[int, ...]],
    is_time_series: bool,
    rank_shape: tuple[int, ...],
) -> None:
    rng = torch.Generator().manual_seed(67)
    vertex_dim = int(is_time_series)
    samples = [
        [
            torch.randn(
                (*((2,) if is_time_series else ()), rows, *rank_shape, 2),
                generator=rng,
                dtype=torch.float64,
                requires_grad=True,
            )
            for rows in counts
        ]
        for counts in sample_rows
    ]
    batched = {}
    batch_info = {}
    references = {}
    for i, branch in enumerate(zip(*samples, strict=True)):
        name = f"input_{i}"
        reference = f"mesh_{i}"
        batched[name], batch_info[reference] = to_batch(
            [
                phlower_tensor(
                    value,
                    dimension={"L": 1, "T": -1},
                    is_time_series=is_time_series,
                )
                for value in branch
            ]
        )
        references[name] = reference

    # Reference-map order must not override input order.
    model = VertexConcatenate.from_setting(
        VertexConcatenateSetting(
            unbatch_keys=dict(reversed(list(references.items())))
        )
    )
    result = model(
        phlower_tensor_collection(batched),
        field_data=SimulationField({}, batch_info),
    )

    separate = [torch.cat(branches, dim=vertex_dim) for branches in samples]
    expected = torch.cat(separate, dim=vertex_dim)
    torch.testing.assert_close(result.to_tensor(), expected, rtol=0, atol=0)
    for actual, reference in zip(
        unbatch(result, n_nodes=[sum(counts) for counts in sample_rows]),
        separate,
        strict=True,
    ):
        torch.testing.assert_close(
            actual.to_tensor(), reference, rtol=0, atol=0
        )
    assert result.is_time_series == is_time_series
    assert result.shape_pattern.nodes_dim == vertex_dim
    assert (
        result.dimension.to_dict()
        == phlower_dimension_tensor({"L": 1, "T": -1}).to_dict()
    )

    weights = torch.arange(
        1, expected.numel() + 1, dtype=expected.dtype
    ).reshape(expected.shape)
    leaves = [value for branches in samples for value in branches]
    actual_gradients = torch.autograd.grad(
        (result.to_tensor().square() * weights).sum(), leaves
    )
    expected_gradients = torch.autograd.grad(
        (expected.square() * weights).sum(), leaves
    )
    for actual, reference in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test__multibatch_through_collate_and_module_adapter() -> None:
    samples = [
        {
            "surface": np.array([[1.0], [2.0]], dtype=np.float32),
            "volume": np.array([[3.0]], dtype=np.float32),
        },
        {
            "surface": np.array([[4.0]], dtype=np.float32),
            "volume": np.array([[5.0], [6.0], [7.0]], dtype=np.float32),
        },
    ]
    batch = PhlowerCollateFn(device="cpu")(
        [
            LumpedArrayData(
                x_data={
                    key: phlower_array(value) for key, value in data.items()
                },
                y_data={},
                field_data={
                    f"{key}_mesh": phlower_array(value)
                    for key, value in data.items()
                },
            )
            for data in samples
        ]
    )
    setting = ModuleSetting(
        name="PACK_VERTICES",
        nn_type="VertexConcatenate",
        input_keys=["volume", "surface"],
        output_key="vertices",
        nn_parameters={
            "unbatch_keys": {
                "surface": "surface_mesh",
                "volume": "volume_mesh",
            }
        },
    )
    setting.resolve({"surface": 1, "volume": 1})
    model = PhlowerModuleAdapter.from_setting(setting)
    model.train()

    result = model(batch.x_data, field_data=batch.field_data)["vertices"]

    np.testing.assert_array_equal(
        result.to_numpy(), [[3.0], [1.0], [2.0], [5.0], [6.0], [7.0], [4.0]]
    )


@pytest.mark.parametrize(
    "unbatch_keys, counts, message",
    [
        ({"a": "mesh"}, {"mesh": (1, 1)}, "map every input key"),
        ({"a": "a", "b": "b"}, {"a": (1, 1), "b": (2,)}, "same number"),
        ({"a": "mesh", "b": "mesh"}, {"mesh": (1,)}, "counts must match"),
        ({"a": "mesh", "b": "mesh"}, {"mesh": (-1, 3)}, "counts must match"),
        ({"a": "mesh", "b": "mesh"}, {"mesh": ()}, "counts must match"),
    ],
)
def test__rejects_invalid_batch_references(
    unbatch_keys: dict[str, str],
    counts: dict[str, tuple[int, ...]],
    message: str,
) -> None:
    inputs = phlower_tensor_collection(
        {key: phlower_tensor(torch.ones(2, 3)) for key in ("a", "b")}
    )
    field = SimulationField(
        {},
        {
            key: GraphBatchInfo([], [], n_nodes=value)
            for key, value in counts.items()
        },
    )
    with pytest.raises(ValueError, match=message):
        VertexConcatenate(unbatch_keys=unbatch_keys)(inputs, field_data=field)


def test__unbatch_requires_field_data() -> None:
    inputs = phlower_tensor_collection(
        {key: phlower_tensor(torch.ones(2, 3)) for key in ("a", "b")}
    )
    with pytest.raises(ValueError, match="field data is not provided"):
        VertexConcatenate(unbatch_keys={"a": "a", "b": "b"})(inputs)
