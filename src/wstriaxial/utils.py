import math
from typing import Any

import numpy as np


def is_scalar_shape(value: Any) -> bool:
    return np.asarray(value).shape == ()


def finalize_numeric_output(value: Any, *, scalar_output: bool) -> float | np.ndarray:
    array = np.asarray(value, dtype=float)
    if scalar_output:
        return float(array.reshape(()))
    return array


def floats_close(
    left: float | None,
    right: float | None,
    *,
    atol: float = 1.0e-12,
    rtol: float = 1.0e-12,
) -> bool:
    if left is None or right is None:
        return left is right
    return math.isclose(left, right, abs_tol=atol, rel_tol=rtol)
