from collections.abc import Callable, Iterator, Sequence
from types import ModuleType
from typing import Any, Literal, assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import scipy.sparse as sp

from sklearn.base import BaseEstimator
from sklearn.utils.multiclass import (
    _FN_UNIQUE_LABELS,
    _check_partial_fit_first_call,
    _is_integral_float,
    _ovr_decision_function,
    _unique_indicator,
    _unique_multiclass,
    check_classification_targets,
    class_distribution,
    is_multilabel,
    type_of_target,
    unique_labels,
)

type _KnownType = Literal[
    "continuous", "continuous-multioutput", "binary", "multiclass", "multiclass-multioutput", "multilabel-indicator"
]
type _TargetType = _KnownType | Literal["unknown"]

# a series, e.g. of pandas: it can be converted to an array
class _Series:
    def __len__(self, /) -> int: ...
    def __array__(self, /) -> onp.Array1D[np.int64]: ...

y: onp.Array1D[np.int64]
y_names: onp.Array1D[np.str_]
y_series: _Series
names: list[str]
names_tuple: tuple[str, ...]
# this is how some projects annotate the `y` of their estimators
y_like: npt.ArrayLike
y_objects: Sequence[object]
y_any: Any
y_iterator: Iterator[int]
y_or_none: npt.ArrayLike | None

# several outputs, or a label indicator matrix
Y: onp.Array2D[np.int64]
Y_names: onp.Array2D[np.str_]
Y_any: onp.ArrayND[Any]
rows: list[list[int]]
Y_csc_matrix: sp.csc_matrix[np.int64]
Y_csr_array: sp.csr_array[np.float64]
Y_csc_array: sp.csc_array[np.bool]

sample_weight: onp.Array1D[np.float64]
predictions: onp.Array2D[np.bool]
confidences: onp.Array2D[np.float32]
np_int: np.int64
xp: ModuleType
clf: BaseEstimator
types: set[str]
known_types: set[_KnownType]
flag: bool

###
# the type of the target

assert_type(type_of_target(y), _TargetType)
assert_type(type_of_target(y_names, "y"), _TargetType)
assert_type(type_of_target(y=y_series, input_name="y", raise_unknown=False), _TargetType)
assert_type(type_of_target(names, "y", False), _TargetType)
assert_type(type_of_target(y_like), _TargetType)
assert_type(type_of_target(y_objects), _TargetType)
assert_type(type_of_target(y_any), _TargetType)
assert_type(type_of_target(Y), _TargetType)
assert_type(type_of_target(rows), _TargetType)
assert_type(type_of_target(Y_csc_matrix), _TargetType)
assert_type(type_of_target(Y_csr_array), _TargetType)
assert_type(type_of_target([0.1, 0.6]), _TargetType)
assert_type(type_of_target(("spam", "ham")), _TargetType)
assert_type(type_of_target(range(3)), _TargetType)
# the rows can hold different kinds of numbers
assert_type(type_of_target([[0.5, 1.5], [0, 1]]), _TargetType)
# it can be compared with a string
assert_type(type_of_target(y) == "binary", bool)
assert_type(type_of_target(y).startswith("multilabel"), bool)

assert_type(type_of_target(y, raise_unknown=flag), _TargetType)
assert_type(type_of_target(y, "y", True), _TargetType)

# it is never "unknown" if that raises an exception instead
assert_type(type_of_target(y, raise_unknown=True), _KnownType)
assert_type(type_of_target(y_names, "y", raise_unknown=True), _KnownType)
assert_type(type_of_target(y=y_series, input_name="y", raise_unknown=True), _KnownType)
assert_type(type_of_target(y_like, raise_unknown=True), _KnownType)
assert_type(type_of_target(y_objects, raise_unknown=True), _KnownType)
assert_type(type_of_target(y_any, raise_unknown=True), _KnownType)
assert_type(type_of_target(Y_csc_matrix, raise_unknown=True), _KnownType)
assert_type(type_of_target([[0.5, 1.5], [0, 1]], raise_unknown=True), _KnownType)

type_of_target()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
type_of_target(None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
type_of_target(y_or_none)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
type_of_target({0, 1})  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
type_of_target(y_iterator)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
type_of_target(clf)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
type_of_target(y, None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
type_of_target(y, 1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
type_of_target(y, raise_unknown="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
type_of_target(y, raise_unknown=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
type_of_target(y, "y", False, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
type_of_target(raise_unknown=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
type_of_target(None, raise_unknown=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
type_of_target(y, 1, raise_unknown=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
type_of_target(y, None, raise_unknown=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# these look at the type of the target as well

assert_type(check_classification_targets(y), None)
assert_type(check_classification_targets(y=y_series), None)
assert_type(check_classification_targets(names), None)
assert_type(check_classification_targets(y_like), None)
assert_type(check_classification_targets(y_objects), None)
assert_type(check_classification_targets(rows), None)
assert_type(check_classification_targets(Y_csr_array), None)
assert_type(check_classification_targets(Y_csc_matrix), None)

check_classification_targets()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
check_classification_targets(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_classification_targets({0, 1})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_classification_targets(y, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

# everything can be tested for a label indicator matrix
assert_type(is_multilabel(Y), bool)
assert_type(is_multilabel(y=[[1], [0, 2], []]), bool)
assert_type(is_multilabel(Y_csc_matrix), bool)
assert_type(is_multilabel(y_like), bool)
assert_type(is_multilabel(None), bool)

is_multilabel()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
is_multilabel(Y, Y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# the sorted labels

assert_type(unique_labels(y), onp.Array1D[Any])
assert_type(unique_labels(y_names, names, names_tuple), onp.Array1D[Any])
assert_type(unique_labels(y_series, [3, 5, 5, 7]), onp.Array1D[Any])
assert_type(unique_labels(y_like), onp.Array1D[Any])
assert_type(unique_labels(y_objects), onp.Array1D[Any])
assert_type(unique_labels(y_any, y_any), onp.Array1D[Any])
assert_type(unique_labels(Y, [[0, 1, 1], [1, 0, 0]]), onp.Array1D[Any])
assert_type(unique_labels([[0.0, 1.0], [0, 1]]), onp.Array1D[Any])
assert_type(unique_labels(Y_csc_matrix, Y_csr_array, Y_csc_array), onp.Array1D[Any])
assert_type(unique_labels(*[y, y]), onp.Array1D[Any])
assert_type(unique_labels(y, ys_types=None), onp.Array1D[Any])
assert_type(unique_labels(y, y, ys_types={"multiclass"}), onp.Array1D[Any])
assert_type(unique_labels(y, y, ys_types=types), onp.Array1D[Any])
assert_type(unique_labels(y, y, ys_types=known_types), onp.Array1D[Any])
assert_type(unique_labels(y, y, ys_types={type_of_target(y)}), onp.Array1D[Any])
# the type of the labels depends on the data
assert_type(unique_labels(y)[0], Any)

unique_labels(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
unique_labels(y, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
unique_labels({0, 1})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
unique_labels(y_iterator)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
unique_labels(y, ys_types="multiclass")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
unique_labels(y, ys_types=["multiclass"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
unique_labels(y, ys_types=frozenset({"multiclass"}))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the functions that do this, for each type of target
assert_type(_unique_multiclass(y), onp.Array1D[np.int64])
assert_type(_unique_multiclass(y=Y_names, xp=xp), onp.Array1D[np.str_])
assert_type(_unique_multiclass(y_series, None), onp.Array1D[np.int64])
assert_type(_unique_multiclass(names), set[str])
assert_type(_unique_multiclass(y=names_tuple, xp=xp), set[str])
assert_type(_unique_multiclass(y_iterator, None), set[int])
assert_type(_unique_indicator(Y), onp.Array1D[np.int64])
assert_type(_unique_indicator(y=rows, xp=xp), onp.Array1D[np.int64])
assert_type(_unique_indicator([[0.0, 1.0], [0, 1]], None), onp.Array1D[np.int64])
assert_type(_unique_indicator(Y_csc_matrix), onp.Array1D[np.int64])
assert_type(_unique_indicator(Y_csc_array), onp.Array1D[np.int64])
assert_type(_FN_UNIQUE_LABELS, dict[str, Callable[..., onp.Array1D[Any] | set[Any]]])

_unique_multiclass()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_unique_multiclass(1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_unique_multiclass(y, "numpy")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_unique_multiclass(names, "numpy")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_unique_indicator()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_unique_indicator(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_unique_indicator([0, 1, 1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_unique_indicator(Y, "numpy")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the helper functions

assert_type(_is_integral_float(sample_weight), bool)
assert_type(_is_integral_float(y=Y), bool)

_is_integral_float()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_is_integral_float(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_is_integral_float(y_series)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_check_partial_fit_first_call(clf), bool)
assert_type(_check_partial_fit_first_call(clf=clf, classes=y), bool)
assert_type(_check_partial_fit_first_call(clf, names), bool)
assert_type(_check_partial_fit_first_call(clf, classes=y_like), bool)
assert_type(_check_partial_fit_first_call(clf, y_or_none), bool)

_check_partial_fit_first_call()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_partial_fit_first_call(clf, {0, 1})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the classes of each column, their number, and their share

assert_type(class_distribution(Y), tuple[list[onp.Array1D[np.int64]], list[int], list[onp.Array1D[np.float64]]])
assert_type(
    class_distribution(y=Y_names, sample_weight=sample_weight),
    tuple[list[onp.Array1D[np.str_]], list[int], list[onp.Array1D[np.float64]]],
)
assert_type(class_distribution(Y_any, [1, 0.5, 2]), tuple[list[onp.Array1D[Any]], list[int], list[onp.Array1D[np.float64]]])
assert_type(class_distribution(Y_csc_matrix), tuple[list[onp.Array1D[np.int64]], list[int], list[onp.Array1D[np.float64]]])
assert_type(
    class_distribution(y=Y_csr_array, sample_weight=None),
    tuple[list[onp.Array1D[np.float64]], list[int], list[onp.Array1D[np.float64]]],
)
assert_type(
    class_distribution(Y_csc_array, [1, 0.5, 2]), tuple[list[onp.Array1D[np.bool]], list[int], list[onp.Array1D[np.float64]]]
)

class_distribution()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# this has to be an array with two dimensions, or sparse
class_distribution(rows)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
class_distribution(y)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
class_distribution(y_series)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
class_distribution(Y, "balanced")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
class_distribution(Y, rows)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
class_distribution(Y_csc_matrix, "balanced")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
class_distribution(Y_csc_matrix, rows)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# the decision function of one classifier for each class, from the ones for each pair of classes

assert_type(_ovr_decision_function(predictions, confidences, 3), onp.Array2D[np.float64])
assert_type(_ovr_decision_function(predictions=Y, confidences=Y, n_classes=np_int), onp.Array2D[np.float64])
assert_type(_ovr_decision_function(confidences, predictions, 3), onp.Array2D[np.float64])
assert_type(_ovr_decision_function(Y_any, Y_any, len(y)), onp.Array2D[np.float64])

_ovr_decision_function(predictions, confidences)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
# these have to be arrays with two dimensions
_ovr_decision_function(rows, confidences, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ovr_decision_function(predictions, rows, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ovr_decision_function(y, confidences, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ovr_decision_function(predictions, y, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ovr_decision_function(y_series, confidences, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ovr_decision_function(predictions, y_series, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ovr_decision_function(Y_names, confidences, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ovr_decision_function(predictions, Y_names, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ovr_decision_function(predictions, confidences, 3.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ovr_decision_function(predictions, confidences, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
