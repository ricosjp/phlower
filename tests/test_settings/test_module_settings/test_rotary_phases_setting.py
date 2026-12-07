import pytest
from pydantic import ValidationError

from phlower.settings import ModuleSetting
from phlower.settings._module_settings import RotaryPhasesSetting


@pytest.mark.parametrize(
    "axes, width, heads, pairs", [(1, 8, 2, 2), (2, 30, 3, 5), (3, 48, 3, 8)]
)
@pytest.mark.parametrize("infer_input_width", [False, True])
def test__resolves_phase_width(
    axes: int, width: int, heads: int, pairs: int, infer_input_width: bool
) -> None:
    setting = ModuleSetting(
        name="ROTARY_PHASES",
        nn_type="RotaryPhases",
        input_keys=["positions"],
        output_key="phases",
        nn_parameters={
            "width": width,
            "heads": heads,
            "nodes": [-1, pairs] if infer_input_width else None,
        },
    )
    setting.resolve({"positions": axes})

    assert setting.nn_parameters.get_n_nodes() == [axes, pairs]
    assert setting.get_output_info() == {"phases": pairs}
    assert (
        ModuleSetting(**setting.model_dump()).model_dump()
        == setting.model_dump()
    )


@pytest.mark.parametrize(
    "width, heads",
    [(32, 3), (18, 2)],
    ids=["indivisible-width", "odd-head-width"],
)
def test__rejects_invalid_rotary_width_at_parse(width: int, heads: int) -> None:
    with pytest.raises(ValueError, match="Width must split into heads"):
        ModuleSetting(
            name="ROTARY_PHASES",
            nn_type="RotaryPhases",
            input_keys=["position"],
            nn_parameters={"width": width, "heads": heads},
        )


def test__rejects_too_few_frequencies_at_resolution() -> None:
    setting = ModuleSetting(
        name="ROTARY_PHASES",
        nn_type="RotaryPhases",
        input_keys=["position"],
        nn_parameters={"width": 8, "heads": 2},
    )

    with pytest.raises(ValueError, match="Position encoding needs a frequency"):
        setting.resolve({"position": 3})


@pytest.mark.parametrize(
    "inputs, message",
    [
        ({"position": 3, "other": 3}, "Expected one input"),
        ({"position": 0}, "Expected positive input widths"),
        ({"position": -1}, "Expected positive input widths"),
    ],
)
def test__rejects_incompatible_inputs(
    inputs: dict[str, int], message: str
) -> None:
    setting = ModuleSetting(
        name="ROTARY_PHASES",
        nn_type="RotaryPhases",
        input_keys=list(inputs),
        nn_parameters={"width": 48, "heads": 3},
    )
    with pytest.raises(ValueError, match=message):
        setting.resolve(inputs)


@pytest.mark.parametrize(
    "parameters",
    [
        {"width": 0, "heads": 3},
        {"width": 48, "heads": 0},
        {"width": 48, "heads": -1},
        {"width": 48, "heads": 3, "max_wavelength": 0},
        {"width": 48, "heads": 3, "max_wavelength": float("inf")},
        {"width": 48, "heads": 3, "max_wavelength": float("nan")},
        {"width": 48, "heads": 3, "float_type": "int64"},
        {"width": 48, "heads": 3, "float_type": "complex64"},
        {"width": 48, "heads": 3, "float_type": "invalid"},
    ],
)
def test__rejects_invalid_parameters(parameters: dict) -> None:
    with pytest.raises(ValidationError):
        RotaryPhasesSetting(**parameters)


def test__rejects_nodes_inconsistent_with_phase_width() -> None:
    setting = ModuleSetting(
        name="ROTARY_PHASES",
        nn_type="RotaryPhases",
        input_keys=["positions"],
        nn_parameters={"nodes": [-1, 9], "width": 48, "heads": 3},
    )
    with pytest.raises(ValueError, match="Inconsistent nodes"):
        setting.resolve({"positions": 3})


@pytest.mark.parametrize(
    "name", ["width", "heads", "max_wavelength", "float_type"]
)
def test__configuration_fields_are_frozen(name: str) -> None:
    setting = RotaryPhasesSetting(width=48, heads=3)
    with pytest.raises(ValidationError, match="frozen"):
        setattr(setting, name, 10)
