from types import ModuleType
from typing import Any, Literal, overload

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import optype.numpy.compat as npc

from sklearn._typing import Bool, Float, ToFloat1D2D

__all__ = [
    "d2_absolute_error_score",
    "d2_pinball_score",
    "d2_tweedie_score",
    "explained_variance_score",
    "max_error",
    "mean_absolute_error",
    "mean_absolute_percentage_error",
    "mean_gamma_deviance",
    "mean_pinball_loss",
    "mean_poisson_deviance",
    "mean_squared_error",
    "mean_squared_log_error",
    "mean_tweedie_deviance",
    "median_absolute_error",
    "r2_score",
    "root_mean_squared_error",
    "root_mean_squared_log_error",
]

type _YType = Literal["continuous", "continuous-multioutput"]
type _MultiOutput = Literal["raw_values", "uniform_average", "variance_weighted"]

# The dtypes of the numbers, which `check_array` keeps as they are
type _Number = npc.floating | npc.integer | np.bool
# The dtypes of the sample weights that `_check_sample_weight` returns
type _Weight = np.float32 | np.float64

###

# NOTE: These two return the targets with two dimensions, and the `multioutput` as it was passed, unless it holds weights:
# those are returned as an array. The `dtype` is the one of `check_array`: "numeric", a dtype, or a list of dtypes.
def _check_reg_targets(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    sample_weight: onp.ToFloat1D | None,
    multioutput: _MultiOutput | onp.ToFloat1D | None,
    dtype: npt.DTypeLike | None = "numeric",
    xp: ModuleType | None = None,
    device: Any = None,
) -> tuple[
    _YType, onp.Array2D[_Number], onp.Array2D[_Number], onp.Array1D[_Weight] | None, _MultiOutput | onp.Array1D[_Number] | None
]: ...
def _check_reg_targets_with_floating_dtype(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    sample_weight: onp.ToFloat1D | None,
    multioutput: _MultiOutput | onp.ToFloat1D | None,
    xp: ModuleType | None = None,
    device: Any = None,
) -> tuple[
    _YType,
    onp.Array2D[npc.floating],
    onp.Array2D[npc.floating],
    onp.Array1D[_Weight] | None,
    _MultiOutput | onp.Array1D[_Number] | None,
]: ...

###
# NOTE: The functions that have a `multioutput` return a `float`: the average over the outputs. Only with
# `multioutput="raw_values"` they return an array, which holds the value of each output. Its dtype depends on the dtypes of
# the targets: it is `float64` for lists and for integers, and e.g. `float32` if both targets are `float32` arrays.

@overload
def mean_absolute_error(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    multioutput: Literal["uniform_average"] | onp.ToFloat1D = "uniform_average",
) -> float: ...
@overload
def mean_absolute_error(
    y_true: ToFloat1D2D, y_pred: ToFloat1D2D, *, sample_weight: onp.ToFloat1D | None = None, multioutput: Literal["raw_values"]
) -> onp.Array1D[npc.floating]: ...

#
@overload
def mean_pinball_loss(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    alpha: Float = 0.5,
    multioutput: Literal["uniform_average"] | onp.ToFloat1D = "uniform_average",
) -> float: ...
@overload
def mean_pinball_loss(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    alpha: Float = 0.5,
    multioutput: Literal["raw_values"],
) -> onp.Array1D[npc.floating]: ...

#
@overload
def mean_absolute_percentage_error(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    multioutput: Literal["uniform_average"] | onp.ToFloat1D = "uniform_average",
) -> float: ...
@overload
def mean_absolute_percentage_error(
    y_true: ToFloat1D2D, y_pred: ToFloat1D2D, *, sample_weight: onp.ToFloat1D | None = None, multioutput: Literal["raw_values"]
) -> onp.Array1D[npc.floating]: ...

#
@overload
def mean_squared_error(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    multioutput: Literal["uniform_average"] | onp.ToFloat1D = "uniform_average",
) -> float: ...
@overload
def mean_squared_error(
    y_true: ToFloat1D2D, y_pred: ToFloat1D2D, *, sample_weight: onp.ToFloat1D | None = None, multioutput: Literal["raw_values"]
) -> onp.Array1D[npc.floating]: ...

#
@overload
def root_mean_squared_error(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    multioutput: Literal["uniform_average"] | onp.ToFloat1D = "uniform_average",
) -> float: ...
@overload
def root_mean_squared_error(
    y_true: ToFloat1D2D, y_pred: ToFloat1D2D, *, sample_weight: onp.ToFloat1D | None = None, multioutput: Literal["raw_values"]
) -> onp.Array1D[npc.floating]: ...

#
@overload
def mean_squared_log_error(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    multioutput: Literal["uniform_average"] | onp.ToFloat1D = "uniform_average",
) -> float: ...
@overload
def mean_squared_log_error(
    y_true: ToFloat1D2D, y_pred: ToFloat1D2D, *, sample_weight: onp.ToFloat1D | None = None, multioutput: Literal["raw_values"]
) -> onp.Array1D[npc.floating]: ...

#
@overload
def root_mean_squared_log_error(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    multioutput: Literal["uniform_average"] | onp.ToFloat1D = "uniform_average",
) -> float: ...
@overload
def root_mean_squared_log_error(
    y_true: ToFloat1D2D, y_pred: ToFloat1D2D, *, sample_weight: onp.ToFloat1D | None = None, multioutput: Literal["raw_values"]
) -> onp.Array1D[npc.floating]: ...

#
@overload
def median_absolute_error(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    multioutput: Literal["uniform_average"] | onp.ToFloat1D = "uniform_average",
    sample_weight: onp.ToFloat1D | None = None,
) -> float: ...
@overload
def median_absolute_error(
    y_true: ToFloat1D2D, y_pred: ToFloat1D2D, *, multioutput: Literal["raw_values"], sample_weight: onp.ToFloat1D | None = None
) -> onp.Array1D[npc.floating]: ...

#
@overload
def _assemble_fraction_of_explained_deviance(
    numerator: onp.Array1D[npc.floating],
    denominator: onp.Array1D[npc.floating],
    n_outputs: int,
    multioutput: Literal["uniform_average", "variance_weighted"] | onp.ToFloat1D | None,
    force_finite: Bool,
    xp: ModuleType,
    device: Any,
) -> float: ...
@overload
def _assemble_fraction_of_explained_deviance(
    numerator: onp.Array1D[npc.floating],
    denominator: onp.Array1D[npc.floating],
    n_outputs: int,
    multioutput: Literal["raw_values"],
    force_finite: Bool,
    xp: ModuleType,
    device: Any,
) -> onp.Array1D[npc.floating]: ...

#
@overload
def explained_variance_score(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    multioutput: Literal["uniform_average", "variance_weighted"] | onp.ToFloat1D = "uniform_average",
    force_finite: Bool = True,
) -> float: ...
@overload
def explained_variance_score(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    multioutput: Literal["raw_values"],
    force_finite: Bool = True,
) -> onp.Array1D[npc.floating]: ...

# NOTE: With fewer than two samples this warns and returns `float("nan")`, also with `multioutput="raw_values"`.
@overload
def r2_score(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    multioutput: Literal["uniform_average", "variance_weighted"] | onp.ToFloat1D | None = "uniform_average",
    force_finite: Bool = True,
) -> float: ...
@overload
def r2_score(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    multioutput: Literal["raw_values"],
    force_finite: Bool = True,
) -> onp.Array1D[npc.floating]: ...

###
# NOTE: The functions below that have no `multioutput` only support a single output: they are documented with targets of
# shape `(n_samples,)`, and raise if there are several outputs.

def max_error(y_true: onp.ToFloat1D, y_pred: onp.ToFloat1D) -> float: ...

# NOTE: This is called with the validated targets, which are arrays. `d2_tweedie_score` passes the average of `y_true` as
# `y_pred`, hence the number.
def _mean_tweedie_deviance(
    y_true: onp.ArrayND[npc.floating],
    y_pred: onp.ArrayND[npc.floating] | Float,
    sample_weight: onp.ArrayND[npc.floating] | None,
    power: Float,
) -> float: ...
def mean_tweedie_deviance(
    y_true: onp.ToFloat1D, y_pred: onp.ToFloat1D, *, sample_weight: onp.ToFloat1D | None = None, power: Float = 0
) -> float: ...
def mean_poisson_deviance(
    y_true: onp.ToFloat1D, y_pred: onp.ToFloat1D, *, sample_weight: onp.ToFloat1D | None = None
) -> float: ...
def mean_gamma_deviance(y_true: onp.ToFloat1D, y_pred: onp.ToFloat1D, *, sample_weight: onp.ToFloat1D | None = None) -> float: ...

# NOTE: With fewer than two samples these three warn and return `float("nan")`, also with `multioutput="raw_values"`.
def d2_tweedie_score(
    y_true: onp.ToFloat1D, y_pred: onp.ToFloat1D, *, sample_weight: onp.ToFloat1D | None = None, power: Float = 0
) -> float: ...

#
@overload
def d2_pinball_score(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    alpha: Float = 0.5,
    multioutput: Literal["uniform_average"] | onp.ToFloat1D = "uniform_average",
) -> float: ...
@overload
def d2_pinball_score(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    alpha: Float = 0.5,
    multioutput: Literal["raw_values"],
) -> onp.Array1D[npc.floating]: ...

#
@overload
def d2_absolute_error_score(
    y_true: ToFloat1D2D,
    y_pred: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    multioutput: Literal["uniform_average"] | onp.ToFloat1D = "uniform_average",
) -> float: ...
@overload
def d2_absolute_error_score(
    y_true: ToFloat1D2D, y_pred: ToFloat1D2D, *, sample_weight: onp.ToFloat1D | None = None, multioutput: Literal["raw_values"]
) -> onp.Array1D[npc.floating]: ...
