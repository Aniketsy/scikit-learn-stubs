from types import ModuleType
from typing import Literal, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn.metrics import (
    d2_absolute_error_score,
    d2_pinball_score,
    d2_tweedie_score,
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_gamma_deviance,
    mean_pinball_loss,
    mean_poisson_deviance,
    mean_squared_error,
    mean_squared_log_error,
    mean_tweedie_deviance,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
    root_mean_squared_log_error,
)
from sklearn.metrics._regression import (
    _assemble_fraction_of_explained_deviance,
    _check_reg_targets,
    _check_reg_targets_with_floating_dtype,
    _mean_tweedie_deviance,
)

type _Number = npc.floating | npc.integer | np.bool

# the targets of one output
y_true: onp.Array1D[np.float64]
y_pred: onp.Array1D[np.float64]
# the targets of two outputs
Y_true: onp.Array2D[np.float64]
Y_pred: onp.Array2D[np.float32]

sample_weight: onp.Array1D[np.float64]
output_weights: onp.Array1D[np.float64]

###
# The result is a number: the average over the outputs, if there are several.

assert_type(mean_absolute_error(y_true, y_pred), float)
assert_type(mean_pinball_loss(y_true, y_pred), float)
assert_type(mean_absolute_percentage_error(y_true, y_pred), float)
assert_type(mean_squared_error(y_true, y_pred), float)
assert_type(root_mean_squared_error(y_true, y_pred), float)
assert_type(mean_squared_log_error(y_true, y_pred), float)
assert_type(root_mean_squared_log_error(y_true, y_pred), float)
assert_type(median_absolute_error(y_true, y_pred), float)
assert_type(explained_variance_score(y_true, y_pred), float)
assert_type(r2_score(y_true, y_pred), float)
assert_type(d2_pinball_score(y_true, y_pred), float)
assert_type(d2_absolute_error_score(y_true, y_pred), float)

assert_type(mean_squared_error(Y_true, Y_pred), float)
assert_type(mean_squared_error(Y_true, Y_pred, multioutput="uniform_average"), float)
assert_type(r2_score(Y_true, Y_pred, sample_weight=sample_weight, multioutput="uniform_average"), float)

# the average can be weighted, with one weight for each output
assert_type(mean_absolute_error(Y_true, Y_pred, multioutput=[0.3, 0.7]), float)
assert_type(mean_pinball_loss(Y_true, Y_pred, multioutput=(0.3, 0.7)), float)
assert_type(mean_absolute_percentage_error(Y_true, Y_pred, multioutput=[1, 2]), float)
assert_type(mean_squared_error(Y_true, Y_pred, multioutput=output_weights), float)
assert_type(root_mean_squared_error(Y_true, Y_pred, multioutput=output_weights), float)
assert_type(mean_squared_log_error(Y_true, Y_pred, multioutput=output_weights), float)
assert_type(root_mean_squared_log_error(Y_true, Y_pred, multioutput=output_weights), float)
assert_type(median_absolute_error(Y_true, Y_pred, multioutput=output_weights), float)
assert_type(explained_variance_score(Y_true, Y_pred, multioutput=output_weights), float)
assert_type(r2_score(Y_true, Y_pred, multioutput=output_weights), float)
assert_type(d2_pinball_score(Y_true, Y_pred, multioutput=output_weights), float)
assert_type(d2_absolute_error_score(Y_true, Y_pred, multioutput=output_weights), float)

# two of them can also weight the outputs by their variance
assert_type(explained_variance_score(Y_true, Y_pred, multioutput="variance_weighted"), float)
assert_type(r2_score(Y_true, Y_pred, multioutput="variance_weighted"), float)
mean_squared_error(Y_true, Y_pred, multioutput="variance_weighted")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
d2_pinball_score(Y_true, Y_pred, multioutput="variance_weighted")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

# and only `r2_score` accepts `None`, which is the uniform average
assert_type(r2_score(Y_true, Y_pred, multioutput=None), float)
explained_variance_score(Y_true, Y_pred, multioutput=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_squared_error(Y_true, Y_pred, multioutput=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# With "raw_values" the result is an array, which holds the value of each output.

assert_type(mean_absolute_error(Y_true, Y_pred, multioutput="raw_values"), onp.Array1D[npc.floating])
assert_type(mean_pinball_loss(Y_true, Y_pred, multioutput="raw_values"), onp.Array1D[npc.floating])
assert_type(mean_absolute_percentage_error(Y_true, Y_pred, multioutput="raw_values"), onp.Array1D[npc.floating])
assert_type(mean_squared_error(Y_true, Y_pred, multioutput="raw_values"), onp.Array1D[npc.floating])
assert_type(root_mean_squared_error(Y_true, Y_pred, multioutput="raw_values"), onp.Array1D[npc.floating])
assert_type(mean_squared_log_error(Y_true, Y_pred, multioutput="raw_values"), onp.Array1D[npc.floating])
assert_type(root_mean_squared_log_error(Y_true, Y_pred, multioutput="raw_values"), onp.Array1D[npc.floating])
assert_type(median_absolute_error(Y_true, Y_pred, multioutput="raw_values"), onp.Array1D[npc.floating])
assert_type(explained_variance_score(Y_true, Y_pred, multioutput="raw_values"), onp.Array1D[npc.floating])
assert_type(r2_score(Y_true, Y_pred, multioutput="raw_values"), onp.Array1D[npc.floating])
assert_type(d2_pinball_score(Y_true, Y_pred, multioutput="raw_values"), onp.Array1D[npc.floating])
assert_type(d2_absolute_error_score(Y_true, Y_pred, multioutput="raw_values"), onp.Array1D[npc.floating])

# also with the other parameters
assert_type(mean_squared_error(Y_true, Y_pred, sample_weight=sample_weight, multioutput="raw_values"), onp.Array1D[npc.floating])
assert_type(median_absolute_error(Y_true, Y_pred, multioutput="raw_values", sample_weight=None), onp.Array1D[npc.floating])
assert_type(mean_pinball_loss(Y_true, Y_pred, alpha=0.1, multioutput="raw_values"), onp.Array1D[npc.floating])
assert_type(r2_score(Y_true, Y_pred, multioutput="raw_values", force_finite=False), onp.Array1D[npc.floating])

# a `multioutput` that can be either gives either
raw_or_average: Literal["raw_values", "uniform_average"]
assert_type(mean_squared_error(Y_true, Y_pred, multioutput=raw_or_average), float | onp.Array1D[npc.floating])

# the other strings are rejected, and so is a `str` that is not known
name: str
mean_squared_error(Y_true, Y_pred, multioutput="mean")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_squared_error(Y_true, Y_pred, multioutput=name)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
r2_score(Y_true, Y_pred, multioutput="mean")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# and what is not a list of weights
mean_squared_error(Y_true, Y_pred, multioutput=0.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_squared_error(Y_true, Y_pred, multioutput=[[0.3, 0.7]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The functions without a `multioutput` are for a single output, and return a number.

assert_type(max_error(y_true, y_pred), float)
assert_type(mean_tweedie_deviance(y_true, y_pred), float)
assert_type(mean_poisson_deviance(y_true, y_pred), float)
assert_type(mean_gamma_deviance(y_true, y_pred), float)
assert_type(d2_tweedie_score(y_true, y_pred), float)

assert_type(max_error(y_true=[3, 2, 7, 1], y_pred=[4, 2, 7, 1]), float)
assert_type(mean_tweedie_deviance(y_true, y_pred, sample_weight=sample_weight, power=1.5), float)
assert_type(mean_poisson_deviance(y_true, y_pred, sample_weight=sample_weight), float)
assert_type(mean_gamma_deviance(y_true, y_pred, sample_weight=sample_weight), float)
assert_type(d2_tweedie_score(y_true, y_pred, sample_weight=sample_weight, power=2), float)

max_error(y_true, y_pred, multioutput="raw_values")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
max_error(y_true, y_pred, sample_weight=sample_weight)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
mean_tweedie_deviance(y_true, y_pred, multioutput="raw_values")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# their targets are documented with one dimension
max_error([[0.5, 1.5], [2.5, 3.5]], [[0.5, 1.5], [2.5, 3.5]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mean_poisson_deviance([[0.5, 1.5], [2.5, 3.5]], [[0.5, 1.5], [2.5, 3.5]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The targets and the weights are array-likes of numbers.

assert_type(mean_squared_error([3, -0.5, 2, 7], [2.5, 0.0, 2, 8]), float)
assert_type(mean_squared_error((3, -0.5, 2, 7), (2.5, 0.0, 2, 8)), float)
# the examples of the docstrings, in which the rows hold different kinds of numbers
assert_type(mean_squared_error([[0.5, 1], [-1, 1], [7, -6]], [[0, 2], [-1, 2], [8, -5]]), float)
assert_type(r2_score([[0.5, 1], [-1, 1], [7, -6]], [[0, 2], [-1, 2], [8, -5]], multioutput="variance_weighted"), float)
assert_type(
    mean_absolute_error([[0.5, 1], [-1, 1], [7, -6]], [[0, 2], [-1, 2], [8, -5]], multioutput="raw_values"),
    onp.Array1D[npc.floating],
)
assert_type(mean_squared_error([y_true, y_true], [y_pred, y_pred]), float)
assert_type(mean_squared_error([True, False, True], [0.9, 0.2, 0.6]), float)
assert_type(mean_squared_error(range(3), y_pred), float)
assert_type(mean_squared_error(y_true.astype(np.int64), y_pred.astype(np.float32)), float)
assert_type(mean_squared_error(y_true > 0.5, y_pred), float)
assert_type(mean_squared_error(y_true, y_pred, sample_weight=[1, 2, 3]), float)
assert_type(mean_squared_error(y_true, y_pred, sample_weight=sample_weight > 0), float)
assert_type(mean_squared_error(y_true, y_pred, sample_weight=None), float)

y_str: onp.Array1D[np.str_]
y_complex: onp.Array1D[np.complex128]
Y_sparse: sp.csr_matrix[np.float64]

mean_squared_error(["a", "b"], ["a", "c"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mean_squared_error(y_str, y_str)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mean_squared_error(y_complex, y_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mean_squared_error(Y_sparse, Y_sparse)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mean_squared_error([[[0.5, 1.5]]], [[[0.5, 1.5]]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mean_squared_error(0.5, 1.5)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mean_squared_error(y_true, None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mean_squared_error(y_true)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_error(y_true, "abc")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
max_error(y_true, y_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the weights of the samples have one dimension
mean_squared_error(y_true, y_pred, sample_weight=1.0)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_squared_error(y_true, y_pred, sample_weight=[[1.0], [2.0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_squared_error(y_true, y_pred, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# and they are passed by keyword, like the other parameters
mean_squared_error(y_true, y_pred, sample_weight)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
mean_tweedie_deviance(y_true, y_pred, sample_weight)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# The other parameters are validated like those of an estimator.

assert_type(mean_pinball_loss(y_true, y_pred, alpha=0.1), float)
assert_type(mean_pinball_loss(y_true, y_pred, alpha=1), float)
assert_type(mean_pinball_loss(y_true, y_pred, alpha=np.float32(0.1)), float)
assert_type(d2_pinball_score(y_true, y_pred, alpha=np.float32(0.9)), float)
assert_type(mean_tweedie_deviance(y_true, y_pred, power=0), float)
assert_type(mean_tweedie_deviance(y_true, y_pred, power=np.int64(1)), float)
assert_type(d2_tweedie_score(y_true, y_pred, power=np.float32(1.5)), float)
assert_type(explained_variance_score(y_true, y_pred, force_finite=np.False_), float)
assert_type(r2_score(y_true, y_pred, force_finite=np.True_), float)

mean_pinball_loss(y_true, y_pred, alpha="0.1")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_pinball_loss(y_true, y_pred, alpha=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
d2_pinball_score(y_true, y_pred, alpha=np.True_)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_tweedie_deviance(y_true, y_pred, power="1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
d2_tweedie_score(y_true, y_pred, power=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
r2_score(y_true, y_pred, force_finite=1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
explained_variance_score(y_true, y_pred, force_finite=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# not every function has every parameter
mean_squared_error(y_true, y_pred, squared=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
mean_absolute_error(y_true, y_pred, alpha=0.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
mean_squared_error(y_true, y_pred, force_finite=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
d2_absolute_error_score(y_true, y_pred, alpha=0.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###
# The private functions that validate the targets return them with two dimensions.

xp: ModuleType

assert_type(
    _check_reg_targets(y_true, y_pred, None, "uniform_average"),
    tuple[
        Literal["continuous", "continuous-multioutput"],
        onp.Array2D[_Number],
        onp.Array2D[_Number],
        onp.Array1D[np.float32 | np.float64] | None,
        Literal["raw_values", "uniform_average", "variance_weighted"] | onp.Array1D[_Number] | None,
    ],
)
assert_type(
    _check_reg_targets_with_floating_dtype([[1, 2], [3, 4]], Y_pred, [1, 2], [0.3, 0.7], xp=xp, device="cpu"),
    tuple[
        Literal["continuous", "continuous-multioutput"],
        onp.Array2D[npc.floating],
        onp.Array2D[npc.floating],
        onp.Array1D[np.float32 | np.float64] | None,
        Literal["raw_values", "uniform_average", "variance_weighted"] | onp.Array1D[_Number] | None,
    ],
)

assert_type(_check_reg_targets(Y_true, Y_pred, sample_weight, None, dtype=np.float32)[1], onp.Array2D[_Number])
assert_type(
    _check_reg_targets(Y_true, Y_pred, sample_weight, None, [np.float64, np.float32], xp)[0],
    Literal["continuous", "continuous-multioutput"],
)

_check_reg_targets(y_true, y_pred)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_reg_targets(y_true, y_pred, None, "mean")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_reg_targets_with_floating_dtype(y_true, y_pred, None, None, "numeric")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# The scores of the outputs are put together in the same way as above.
numerator: onp.Array1D[np.float64]
denominator: onp.Array1D[np.float64]

assert_type(_assemble_fraction_of_explained_deviance(numerator, denominator, 2, "uniform_average", True, xp, None), float)
assert_type(_assemble_fraction_of_explained_deviance(numerator, denominator, 2, "variance_weighted", False, xp, None), float)
assert_type(_assemble_fraction_of_explained_deviance(numerator, denominator, 2, None, True, xp, None), float)
assert_type(_assemble_fraction_of_explained_deviance(numerator, denominator, 2, output_weights, True, xp, None), float)
assert_type(
    _assemble_fraction_of_explained_deviance(numerator, denominator, 2, "raw_values", True, xp, None), onp.Array1D[npc.floating]
)
_assemble_fraction_of_explained_deviance([1.0, 2.0], [4.0, 8.0], 2, "raw_values", True, xp, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_assemble_fraction_of_explained_deviance(numerator, denominator, 2, "raw_values", True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

assert_type(_mean_tweedie_deviance(y_true, y_pred, None, 0), float)
assert_type(_mean_tweedie_deviance(y_true, np.float64(1.0), sample_weight, 1.5), float)
_mean_tweedie_deviance([1.0, 2.0], [1.0, 2.5], None, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_mean_tweedie_deviance(y_true, y_pred)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
