import torch


def select_float_dtype(float_type: str | None) -> torch.dtype | None:
    """Resolve a floating-point dtype name to a PyTorch dtype.

    Parameters
    ----------
    float_type : str | None
        One of ``float16``, ``bfloat16``, ``float32``, or ``float64``.
        Use ``None`` to leave dtype selection to the caller.

    Returns
    -------
    torch.dtype | None
        The corresponding PyTorch dtype, or ``None`` when no dtype
        was specified.

    Raises
    ------
    ValueError
        If the dtype name is unsupported.
    """
    if float_type is None:
        return None
    float_types = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    if float_type not in float_types:
        raise ValueError(
            "float_type must be float16, bfloat16, float32, float64, or None"
        )
    return float_types[float_type]
