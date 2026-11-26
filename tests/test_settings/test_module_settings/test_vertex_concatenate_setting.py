import pytest

from phlower.settings import ModuleSetting


@pytest.mark.parametrize(
    "inputs", [{"surface": 8, "volume": 8}, {"a": 12, "b": 12, "c": 12}]
)
def test__resolves_to_input_feature_width(inputs: dict[str, int]) -> None:
    setting = ModuleSetting(
        name="PACK_VERTICES",
        nn_type="VertexConcatenate",
        input_keys=list(inputs),
        output_key="vertices",
    )

    setting.resolve(inputs)

    width = next(iter(inputs.values()))
    assert setting.nn_parameters.get_n_nodes() == [width, width]
    assert setting.get_output_info() == {"vertices": width}


@pytest.mark.parametrize(
    "inputs, message",
    [
        ({"surface": 8}, "Expected at least two inputs with equal widths"),
        (
            {"surface": 8, "volume": 4},
            "Expected at least two inputs with equal widths",
        ),
        ({"surface": 0, "volume": 0}, "Expected positive input widths"),
        ({"surface": -1, "volume": -1}, "Expected positive input widths"),
    ],
    ids=["one-input", "different-widths", "zero-width", "negative-width"],
)
def test__rejects_incompatible_vertex_widths(
    inputs: dict[str, int], message: str
) -> None:
    setting = ModuleSetting(
        name="PACK_VERTICES",
        nn_type="VertexConcatenate",
        input_keys=list(inputs),
    )

    with pytest.raises(ValueError, match=message):
        setting.resolve(inputs)


@pytest.mark.parametrize(
    "unbatch_keys",
    [{}, {"surface": "mesh"}, {"surface": "s", "volume": "v", "extra": "e"}],
)
def test__rejects_incomplete_batch_reference_mapping(
    unbatch_keys: dict[str, str],
) -> None:
    setting = ModuleSetting(
        name="PACK_VERTICES",
        nn_type="VertexConcatenate",
        input_keys=["surface", "volume"],
        nn_parameters={"unbatch_keys": unbatch_keys},
    )

    with pytest.raises(ValueError, match="map every input key exactly"):
        setting.resolve({"surface": 8, "volume": 8})
