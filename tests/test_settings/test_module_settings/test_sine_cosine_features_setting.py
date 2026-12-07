import pytest
from pydantic import ValidationError

from phlower.settings import ModuleSetting
from phlower.settings._module_settings import SineCosineFeaturesSetting


@pytest.mark.parametrize("axes, width", [(1, 2), (2, 5), (3, 48)])
@pytest.mark.parametrize("infer_input_width", [False, True])
def test__resolves_features_width(
    axes: int, width: int, infer_input_width: bool
) -> None:
    setting = ModuleSetting(
        name="FEATURES",
        nn_type="SineCosineFeatures",
        input_keys=["position"],
        output_key="features",
        nn_parameters={
            "width": width,
            "nodes": [-1, width] if infer_input_width else None,
        },
    )

    setting.resolve({"position": axes})

    assert setting.nn_parameters.get_n_nodes() == [axes, width]
    assert setting.get_output_info() == {"features": width}
    assert (
        ModuleSetting(**setting.model_dump()).model_dump()
        == setting.model_dump()
    )


@pytest.mark.parametrize(
    "inputs, message",
    [
        ({"position": 3}, "Position encoding needs a frequency per axis"),
        ({"position": 2, "other": 2}, "Expected one input"),
        ({"position": 0}, "Expected positive input widths"),
        ({"position": -1}, "Expected positive input widths"),
    ],
)
def test__rejects_incompatible_features_inputs(
    inputs: dict[str, int], message: str
) -> None:
    setting = ModuleSetting(
        name="FEATURES",
        nn_type="SineCosineFeatures",
        input_keys=list(inputs),
        nn_parameters={"width": 4},
    )

    with pytest.raises(ValueError, match=message):
        setting.resolve(inputs)


@pytest.mark.parametrize(
    "parameters",
    [
        {"width": 0},
        {"width": -1},
        {"width": 8, "max_wavelength": 0},
        {"width": 8, "max_wavelength": -1},
        {"width": 8, "max_wavelength": float("inf")},
        {"width": 8, "max_wavelength": float("nan")},
        {"width": 8, "float_type": "int64"},
        {"width": 8, "float_type": "complex64"},
        {"width": 8, "float_type": "invalid"},
    ],
)
def test__rejects_invalid_parameters(parameters: dict) -> None:
    with pytest.raises(ValidationError):
        SineCosineFeaturesSetting(**parameters)


def test__rejects_nodes_inconsistent_with_output_width() -> None:
    setting = ModuleSetting(
        name="FEATURES",
        nn_type="SineCosineFeatures",
        input_keys=["positions"],
        nn_parameters={"nodes": [-1, 9], "width": 8},
    )
    with pytest.raises(ValueError, match="Inconsistent nodes"):
        setting.resolve({"positions": 3})


@pytest.mark.parametrize("name", ["width", "max_wavelength", "float_type"])
def test__configuration_fields_are_frozen(name: str) -> None:
    setting = SineCosineFeaturesSetting(width=8)
    with pytest.raises(ValidationError, match="frozen"):
        setattr(setting, name, 10)
