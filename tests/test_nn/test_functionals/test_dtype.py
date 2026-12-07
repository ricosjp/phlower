import pytest
import torch

from phlower.nn import functional


@pytest.mark.parametrize(
    "name, expected",
    [
        (None, None),
        ("float16", torch.float16),
        ("bfloat16", torch.bfloat16),
        ("float32", torch.float32),
        ("float64", torch.float64),
    ],
)
def test__select_float_dtype(
    name: str | None, expected: torch.dtype | None
) -> None:
    assert functional.select_float_dtype(name) is expected


def test__select_float_dtype_rejects_integer_dtype() -> None:
    with pytest.raises(ValueError, match="float_type must be"):
        functional.select_float_dtype("int64")
