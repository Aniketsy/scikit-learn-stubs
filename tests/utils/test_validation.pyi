from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import MethodType, ModuleType
from typing import Any, Literal, Self, assert_type, type_check_only
from typing_extensions import TypedDict

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Int
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import (
    as_float_array,
    assert_all_finite,
    check_X_y,
    check_array,
    check_consistent_length,
    check_random_state,
    check_scalar,
    check_symmetric,
    column_or_1d,
    indexable,
)
from sklearn.utils.validation import (
    FLOAT_DTYPES,
    _allclose_dense_sparse,
    _assert_all_finite,
    _assert_all_finite_element_wise,
    _check_categorical_features,
    _check_estimator_name,
    _check_feature_names,
    _check_feature_names_in,
    _check_large_sparse,
    _check_method_params,
    _check_monotonic_cst,
    _check_n_features,
    _check_pos_label_consistency,
    _check_psd_eigenvalues,
    _check_response_method,
    _check_sample_weight,
    _check_y,
    _deprecate_positional_args,
    _ensure_no_complex_data,
    _ensure_sparse_format,
    _estimator_has,
    _generate_get_feature_names_out,
    _get_feature_names,
    _is_arraylike,
    _is_arraylike_not_scalar,
    _is_extension_array_dtype,
    _is_fitted,
    _is_pandas_string_dtype,
    _make_indexable,
    _num_features,
    _num_samples,
    _nw_is_into_df_or_series,
    _pandas_dtype_needs_early_conversion,
    _to_object_array,
    check_is_fitted,
    check_memory,
    check_non_negative,
    has_fit_parameter,
    validate_data,
)

# sparse data: a matrix if the data were a matrix, or else an array
type _CSR = sp.csr_matrix[Any] | sp.csr_array[Any]
type _CSC = sp.csc_matrix[Any] | sp.csc_array[Any]
# what is left if the options do not tell more
type _Unknown = onp.ArrayND[Any] | Any

# The options that do not change the type of the result, all of them at once.
@type_check_only
class _Options(TypedDict):
    accept_large_sparse: bool
    order: Literal["F", "C"] | None
    copy: bool
    force_writeable: bool
    ensure_all_finite: bool | Literal["allow-nan"]
    ensure_min_samples: Int
    ensure_min_features: Int
    estimator: BaseEstimator | str | None

@type_check_only
class _ArrayOptions(_Options, closed=True):
    ensure_non_negative: bool

@type_check_only
class _XyOptions(_Options, closed=True):
    y_numeric: bool

class _Scaler(BaseEstimator):
    def fit(self, /, X: onp.ToFloat2D, y: object = None) -> Self: ...

class _Classifier(ClassifierMixin, BaseEstimator):
    def fit(self, /, X: onp.ToFloat2D, y: onp.ToFloat1D, sample_weight: onp.ToFloat1D | None = None) -> Self: ...
    def predict(self, /, X: onp.ToFloat2D) -> onp.Array1D[np.int64]: ...
    def decision_function(self, /, X: onp.ToFloat2D) -> onp.Array1D[np.float64]: ...

# a mixin has no `fit` of its own, and passes itself to `check_is_fitted` and `validate_data`
class _Mixin:
    def scale(self, /, X: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

# an object with the interface of `joblib.Memory`
class _Memory:
    def cache(self, /, func: Callable[..., object]) -> Callable[..., object]: ...

est: _Scaler
clf: _Classifier
mixin: _Mixin
memory: _Memory

X: onp.Array2D[np.float64]
X_int: onp.Array2D[np.int64]
X_list: list[list[float]]
Y: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
labels: list[str]
weights: onp.Array1D[np.float64]
weights_int: onp.Array1D[np.int64]
# data that are only annotated as `ArrayLike`, or not at all
X_like: npt.ArrayLike
y_like: npt.ArrayLike
X_any: Any
y_any: Any

X_csr: sp.csr_array[np.float64]
X_csr_f32: sp.csr_matrix[np.float32]
X_csc: sp.csc_matrix[np.float64]
X_coo_int: sp.coo_array[np.int64]
# square and symmetric
S: onp.Array2D[np.float64]
S_csr: sp.csr_matrix[np.float64]
S_csc_int: sp.csc_matrix[np.int64]
S_coo_int: sp.coo_array[np.int64]

array_options: _ArrayOptions
xy_options: _XyOptions
# options that are only known when the program runs
some_options: dict[str, Any]
flag: bool
format_name: str
np_int: np.int64
np_float: np.float32
alpha: float
xp: ModuleType
# everything that these parameters accept
any_dtype: type[float] | np.dtype[Any] | str | None
any_dtypes: type[float] | np.dtype[Any] | str | list[Any] | tuple[Any, ...] | None
any_formats: bool | str | list[str] | tuple[str, ...]
any_finite: bool | Literal["allow-nan"]
any_number: float | np.float32 | np.int64
any_attributes: str | list[str] | tuple[str, ...] | None
any_names: list[str] | onp.Array1D[np.object_] | None
no_y: Literal["no_validation"] | None

###
# The data are an array with two dimensions by default, whatever `check_array` gets.

assert_type(check_array(X), onp.Array2D[Any])
assert_type(check_array(array=X_list), onp.Array2D[Any])
assert_type(check_array(X_like), onp.Array2D[Any])
assert_type(check_array(X_any), onp.Array2D[Any])
assert_type(check_array(X, False), onp.Array2D[Any])
assert_type(check_array(X, accept_sparse=False, dtype=any_dtypes, ensure_2d=True, allow_nd=False), onp.Array2D[Any])
assert_type(check_array(X, input_name="X", **array_options), onp.Array2D[Any])

# the dtype of the result is known for a scalar type of numpy, and for a dtype
assert_type(check_array(X, dtype=np.float32), onp.Array2D[np.float32])
assert_type(check_array(X_list, dtype=X.dtype), onp.Array2D[np.float64])
assert_type(check_array(X, False, dtype=np.float32, ensure_2d=True, allow_nd=False), onp.Array2D[np.float32])
assert_type(check_array(X, dtype=np.float32, input_name="X", **array_options), onp.Array2D[np.float32])
# but not for anything else, like several of them
assert_type(check_array(X, dtype="numeric"), onp.Array2D[Any])
assert_type(check_array(X, dtype=None), onp.Array2D[Any])
assert_type(check_array(X, dtype="float32"), onp.Array2D[Any])
assert_type(check_array(X, dtype=float), onp.Array2D[Any])
assert_type(check_array(X, dtype=[np.float64, np.float32]), onp.Array2D[Any])
assert_type(check_array(X, dtype=(np.dtype(np.float64), np.float32)), onp.Array2D[Any])
assert_type(check_array(X, dtype=FLOAT_DTYPES), onp.Array2D[Any])
assert_type(FLOAT_DTYPES, tuple[type[np.float64], type[np.float32], type[np.float16]])

# without `ensure_2d`, or with `allow_nd`, the array can have another number of dimensions
assert_type(check_array(y, ensure_2d=False), onp.ArrayND[Any])
assert_type(check_array(X, ensure_2d=flag), onp.ArrayND[Any])
assert_type(check_array(X, allow_nd=True), onp.ArrayND[Any])
assert_type(check_array(X_list, False, dtype=any_dtypes, allow_nd=flag), onp.ArrayND[Any])
assert_type(check_array(X, ensure_2d=False, allow_nd=True, input_name="X", **array_options), onp.ArrayND[Any])
assert_type(check_array(y, dtype=np.float32, ensure_2d=False), onp.ArrayND[np.float32])
assert_type(check_array(X_list, False, dtype=X.dtype, allow_nd=True), onp.ArrayND[np.float64])
assert_type(
    check_array(X, dtype=np.float32, ensure_2d=flag, allow_nd=flag, input_name="X", **array_options), onp.ArrayND[np.float32]
)

# sparse data stay sparse if their format is accepted
assert_type(check_array(X_csr, "csr"), onp.Array2D[Any] | _CSR)
assert_type(check_array(X, accept_sparse="csr", dtype=np.float64), onp.Array2D[Any] | _CSR)
assert_type(check_array(X_csr, accept_sparse="csr", dtype=any_dtypes, ensure_2d=True, allow_nd=False), onp.Array2D[Any] | _CSR)
assert_type(check_array(X_csr, accept_sparse="csr", input_name="X", **array_options), onp.Array2D[Any] | _CSR)
assert_type(check_array(X_csc, "csc"), onp.Array2D[Any] | _CSC)
assert_type(check_array(X, accept_sparse="csc", dtype=np.float64), onp.Array2D[Any] | _CSC)
assert_type(check_array(X_csc, accept_sparse="csc", dtype=any_dtypes, ensure_2d=True, allow_nd=False), onp.Array2D[Any] | _CSC)
assert_type(check_array(X_csc, accept_sparse="csc", input_name="X", **array_options), onp.Array2D[Any] | _CSC)
assert_type(check_array(X_csr, ["csr", "csc"]), onp.Array2D[Any] | _CSR | _CSC)
assert_type(check_array(X, accept_sparse=("csc", "csr"), dtype=np.float64), onp.Array2D[Any] | _CSR | _CSC)
assert_type(
    check_array(X_csc, accept_sparse=["csc"], dtype=any_dtypes, ensure_2d=True, allow_nd=False), onp.Array2D[Any] | _CSR | _CSC
)
assert_type(check_array(X_csr, accept_sparse=["csr", "csc"], input_name="X", **array_options), onp.Array2D[Any] | _CSR | _CSC)
assert_type(check_array(X_csr, accept_sparse="csr").shape, tuple[int, int])

# with any other format, or if the array can have another number of dimensions, only the array is described
assert_type(check_array(X_csr, True), _Unknown)
assert_type(check_array(X_csr, accept_sparse=flag), _Unknown)
assert_type(check_array(X_coo_int, accept_sparse="coo"), _Unknown)
assert_type(check_array(X_csr, accept_sparse=format_name), _Unknown)
assert_type(check_array(X_coo_int, accept_sparse=["csr", "coo"]), _Unknown)
assert_type(check_array(X_coo_int, accept_sparse=("csr", "coo"), dtype=[np.float64, np.float32]), _Unknown)
assert_type(check_array(X, accept_sparse=flag, dtype=np.float32), _Unknown)
assert_type(check_array(X, accept_sparse=flag, dtype=np.float32, ensure_2d=False), _Unknown)
assert_type(check_array(X_csr, accept_sparse="csr", ensure_2d=False), _Unknown)
assert_type(check_array(X_csr, accept_sparse="csr", allow_nd=True), _Unknown)
assert_type(check_array(X_csc, accept_sparse="csc", ensure_2d=False), _Unknown)
assert_type(check_array(X_csc, accept_sparse="csc", allow_nd=True), _Unknown)
assert_type(check_array(X_csr, accept_sparse=["csr", "csc"], ensure_2d=False), _Unknown)
assert_type(check_array(X_csr, accept_sparse=["csr", "csc"], dtype=np.float64, allow_nd=True), _Unknown)
assert_type(
    check_array(X, accept_sparse=any_formats, dtype=any_dtypes, ensure_2d=flag, allow_nd=flag, input_name="X", **array_options),
    _Unknown,
)
check_array(X_csr, **some_options)

check_array()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_array(X, "csr", True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_array(X, dtyp=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# this option has another name since scikit-learn 1.6
check_array(X, force_all_finite=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_array(X, accept_sparse=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_array(X_csr, accept_sparse={"csr", "csc"})  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_array(X, dtype=64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_array(X, order="c")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_array(X, ensure_all_finite="allow_nan")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_array(X, ensure_min_samples="2")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_array(X, ensure_min_features=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_array(X, input_name=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# these options are only used for their truth
check_array(X, accept_large_sparse=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_array(X, copy=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_array(X, force_writeable="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_array(X, ensure_non_negative=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_array(X, ensure_2d=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_array(X, allow_nd="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# `check_X_y` returns the target as well, which has one dimension.

assert_type(check_X_y(X, y), tuple[onp.Array2D[Any], onp.Array1D[Any]])
assert_type(check_X_y(X=X_list, y=labels), tuple[onp.Array2D[Any], onp.Array1D[Any]])
assert_type(check_X_y(X_like, y_like), tuple[onp.Array2D[Any], onp.Array1D[Any]])
assert_type(check_X_y(X_any, y_any), tuple[onp.Array2D[Any], onp.Array1D[Any]])
assert_type(
    check_X_y(X, y, False, dtype=any_dtypes, ensure_2d=True, allow_nd=False, multi_output=False),
    tuple[onp.Array2D[Any], onp.Array1D[Any]],
)
assert_type(check_X_y(X, y, **xy_options), tuple[onp.Array2D[Any], onp.Array1D[Any]])
assert_type(check_X_y(X_list, labels, dtype=np.float32), tuple[onp.Array2D[np.float32], onp.Array1D[Any]])
assert_type(
    check_X_y(X, y, False, dtype=np.float32, ensure_2d=True, allow_nd=False, multi_output=False),
    tuple[onp.Array2D[np.float32], onp.Array1D[Any]],
)
assert_type(check_X_y(X, y, dtype=X.dtype, **xy_options), tuple[onp.Array2D[np.float64], onp.Array1D[Any]])

# the target can have two dimensions with `multi_output`, and can then also be sparse
assert_type(check_X_y(X_list, Y, multi_output=True), tuple[onp.Array2D[Any], _Unknown])
assert_type(check_X_y(X, X_csr, multi_output=True), tuple[onp.Array2D[Any], _Unknown])
assert_type(
    check_X_y(X, Y, False, dtype=np.float32, ensure_2d=True, allow_nd=False, multi_output=flag), tuple[onp.Array2D[Any], _Unknown]
)
assert_type(check_X_y(X, Y, dtype=any_dtypes, multi_output=True, **xy_options), tuple[onp.Array2D[Any], _Unknown])

assert_type(check_X_y(X_csr, labels, "csr"), tuple[onp.Array2D[Any] | _CSR, onp.Array1D[Any]])
assert_type(
    check_X_y(X_csr, y, accept_sparse="csr", dtype=np.float64, ensure_2d=True, allow_nd=False, multi_output=False),
    tuple[onp.Array2D[Any] | _CSR, onp.Array1D[Any]],
)
assert_type(
    check_X_y(X_csr, y, accept_sparse="csr", dtype=any_dtypes, **xy_options), tuple[onp.Array2D[Any] | _CSR, onp.Array1D[Any]]
)
assert_type(check_X_y(X_csc, labels, "csc"), tuple[onp.Array2D[Any] | _CSC, onp.Array1D[Any]])
assert_type(
    check_X_y(X_csc, y, accept_sparse="csc", dtype=np.float64, ensure_2d=True, allow_nd=False, multi_output=False),
    tuple[onp.Array2D[Any] | _CSC, onp.Array1D[Any]],
)
assert_type(
    check_X_y(X_csc, y, accept_sparse="csc", dtype=any_dtypes, **xy_options), tuple[onp.Array2D[Any] | _CSC, onp.Array1D[Any]]
)
assert_type(check_X_y(X_csr, labels, ["csr", "csc"]), tuple[onp.Array2D[Any] | _CSR | _CSC, onp.Array1D[Any]])
assert_type(
    check_X_y(X_csr, y, accept_sparse=("csr", "csc"), dtype=np.float64, ensure_2d=True, allow_nd=False, multi_output=False),
    tuple[onp.Array2D[Any] | _CSR | _CSC, onp.Array1D[Any]],
)
assert_type(
    check_X_y(X_csr, y, accept_sparse=["csr", "csc"], dtype=any_dtypes, **xy_options),
    tuple[onp.Array2D[Any] | _CSR | _CSC, onp.Array1D[Any]],
)

assert_type(check_X_y(X_csr, y, True), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X_coo_int, labels, accept_sparse="coo"), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X_coo_int, y, accept_sparse=["csr", "coo"]), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X, y, allow_nd=True), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X, y, accept_sparse=flag, dtype=np.float32), tuple[_Unknown, _Unknown])
assert_type(check_X_y(y, y, dtype=np.float64, ensure_2d=False), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X, y, dtype=np.float64, allow_nd=True), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X, Y, accept_sparse=flag, multi_output=True), tuple[_Unknown, _Unknown])
assert_type(check_X_y(y, Y, ensure_2d=False, multi_output=True), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X, Y, allow_nd=True, multi_output=True), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X_csr, y, accept_sparse="csr", ensure_2d=False), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X_csr, y, accept_sparse="csr", allow_nd=True), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X_csr, Y, accept_sparse="csr", multi_output=True), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X_csc, y, accept_sparse="csc", ensure_2d=False), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X_csc, y, accept_sparse="csc", allow_nd=True), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X_csc, Y, accept_sparse="csc", multi_output=True), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X_csr, y, accept_sparse=["csr", "csc"], ensure_2d=False), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X_csr, y, accept_sparse=["csr", "csc"], allow_nd=True), tuple[_Unknown, _Unknown])
assert_type(check_X_y(X_csr, Y, accept_sparse=["csr", "csc"], multi_output=True), tuple[_Unknown, _Unknown])
assert_type(
    check_X_y(X, y, accept_sparse=any_formats, dtype=any_dtypes, ensure_2d=flag, allow_nd=flag, multi_output=flag, **xy_options),
    tuple[_Unknown, _Unknown],
)
check_X_y(X_csr, y, **some_options)

check_X_y(X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, "csr", True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, dtyp=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, force_all_finite=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# unlike in `check_array`
check_X_y(X, y, ensure_non_negative=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, input_name="X")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, accept_sparse=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, dtype=64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, order="c")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, ensure_all_finite="allow_nan")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, ensure_min_samples="2")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, ensure_min_features=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, accept_large_sparse=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, copy=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, force_writeable="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, ensure_2d=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, allow_nd="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, multi_output="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_X_y(X, y, y_numeric=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

assert_type(_check_y(y), onp.Array1D[Any])
assert_type(_check_y(y=y, multi_output=False, y_numeric=flag, estimator="my model"), onp.Array1D[Any])
assert_type(_check_y(labels, False, False, est), onp.Array1D[Any])
assert_type(_check_y(Y, True), _Unknown)
assert_type(_check_y(y=Y, multi_output=flag, y_numeric=flag, estimator="my model"), _Unknown)
assert_type(_check_y(X_csr, True, False, est), _Unknown)

_check_y()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_check_y(y, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_check_y(y, False, "no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

assert_type(column_or_1d(y), onp.Array1D[Any])
assert_type(column_or_1d(labels), onp.Array1D[Any])
assert_type(column_or_1d(y=[0, 1, 1], dtype=any_dtype, input_name="labels", warn=flag, device=None), onp.Array1D[Any])
assert_type(column_or_1d(y, dtype="float32"), onp.Array1D[Any])
assert_type(column_or_1d(y, dtype=float), onp.Array1D[Any])
assert_type(column_or_1d(y, dtype=np.float32), onp.Array1D[np.float32])
assert_type(column_or_1d(y=[0, 1, 1], dtype=X.dtype, input_name="labels", warn=flag, device=None), onp.Array1D[np.float64])

column_or_1d()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
column_or_1d(y, np.float32)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
column_or_1d(y, dtype=[np.float64, np.float32])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
column_or_1d(y, input_name=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
column_or_1d(y, warn="no")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# `validate_data` does the same in the methods of an estimator.

# only `X`
assert_type(validate_data(est, X), onp.Array2D[Any])
assert_type(validate_data(clf, X=X_list, reset=False), onp.Array2D[Any])
assert_type(validate_data(mixin, X_like), onp.Array2D[Any])
assert_type(validate_data(est, X_any), onp.Array2D[Any])
assert_type(validate_data(est, X, y=None), onp.Array2D[Any])
assert_type(
    validate_data(
        est,
        X,
        y=no_y,
        reset=flag,
        validate_separately=False,
        skip_check_array=False,
        accept_sparse=False,
        dtype=any_dtypes,
        ensure_2d=True,
        allow_nd=False,
    ),
    onp.Array2D[Any],
)
assert_type(validate_data(est, X, **array_options), onp.Array2D[Any])
assert_type(validate_data(mixin, X_list, dtype=np.float32), onp.Array2D[np.float32])
assert_type(
    validate_data(
        est,
        X=X,
        y=no_y,
        reset=flag,
        validate_separately=False,
        skip_check_array=False,
        accept_sparse=False,
        dtype=np.float32,
        ensure_2d=True,
        allow_nd=False,
    ),
    onp.Array2D[np.float32],
)
assert_type(validate_data(est, X, dtype=X.dtype, **array_options), onp.Array2D[np.float64])

assert_type(validate_data(mixin, X_csr, accept_sparse="csr"), onp.Array2D[Any] | _CSR)
assert_type(
    validate_data(
        est,
        X=X_csr,
        y=no_y,
        reset=flag,
        validate_separately=False,
        skip_check_array=False,
        accept_sparse="csr",
        dtype=np.float64,
        ensure_2d=True,
        allow_nd=False,
    ),
    onp.Array2D[Any] | _CSR,
)
assert_type(validate_data(est, X_csr, accept_sparse="csr", dtype=any_dtypes, **array_options), onp.Array2D[Any] | _CSR)
assert_type(validate_data(mixin, X_csc, accept_sparse="csc"), onp.Array2D[Any] | _CSC)
assert_type(
    validate_data(
        est,
        X=X_csc,
        y=no_y,
        reset=flag,
        validate_separately=False,
        skip_check_array=False,
        accept_sparse="csc",
        dtype=np.float64,
        ensure_2d=True,
        allow_nd=False,
    ),
    onp.Array2D[Any] | _CSC,
)
assert_type(validate_data(est, X_csc, accept_sparse="csc", dtype=any_dtypes, **array_options), onp.Array2D[Any] | _CSC)
assert_type(validate_data(mixin, X_csr, accept_sparse=["csr", "csc"]), onp.Array2D[Any] | _CSR | _CSC)
assert_type(
    validate_data(
        est,
        X=X_csr,
        y=no_y,
        reset=flag,
        validate_separately=False,
        skip_check_array=False,
        accept_sparse=("csr", "csc"),
        dtype=np.float64,
        ensure_2d=True,
        allow_nd=False,
    ),
    onp.Array2D[Any] | _CSR | _CSC,
)
assert_type(
    validate_data(est, X_csr, accept_sparse=["csr", "csc"], dtype=any_dtypes, **array_options), onp.Array2D[Any] | _CSR | _CSC
)

assert_type(validate_data(mixin, X_csr, accept_sparse=True, dtype=any_dtypes), _Unknown)
assert_type(validate_data(est, X_coo_int, accept_sparse="coo"), _Unknown)
assert_type(validate_data(est, X, skip_check_array=flag), _Unknown)
assert_type(validate_data(est, X, ensure_2d=False), _Unknown)
assert_type(validate_data(est, X, dtype=np.float64, skip_check_array=flag), _Unknown)
assert_type(validate_data(est, X, dtype=np.float64, accept_sparse=flag), _Unknown)
assert_type(validate_data(est, X, dtype=np.float64, ensure_2d=False), _Unknown)
assert_type(validate_data(est, X, dtype=np.float64, allow_nd=True), _Unknown)
assert_type(validate_data(est, X_csr, accept_sparse="csr", skip_check_array=flag), _Unknown)
assert_type(validate_data(est, X_csr, accept_sparse="csr", ensure_2d=False), _Unknown)
assert_type(validate_data(est, X_csr, accept_sparse="csr", allow_nd=True), _Unknown)
assert_type(validate_data(est, X_csc, accept_sparse="csc", skip_check_array=flag), _Unknown)
assert_type(validate_data(est, X_csc, accept_sparse="csc", ensure_2d=False), _Unknown)
assert_type(validate_data(est, X_csc, accept_sparse="csc", allow_nd=True), _Unknown)
assert_type(validate_data(est, X_csr, accept_sparse=["csr", "csc"], skip_check_array=flag), _Unknown)
assert_type(validate_data(est, X_csr, accept_sparse=["csr", "csc"], ensure_2d=False), _Unknown)
assert_type(validate_data(est, X_csr, accept_sparse=["csr", "csc"], allow_nd=True), _Unknown)
assert_type(
    validate_data(
        est,
        X=X_csr,
        y=no_y,
        reset=flag,
        validate_separately=False,
        skip_check_array=flag,
        accept_sparse=any_formats,
        dtype=np.float64,
        ensure_2d=flag,
        allow_nd=flag,
        **array_options,
    ),
    _Unknown,
)

# with `skip_check_array`, the data are returned as they are
assert_type(validate_data(mixin, X_list, skip_check_array=True), list[list[float]])
assert_type(
    validate_data(est, X=X_csr, y=no_y, reset=flag, validate_separately=False, skip_check_array=True, accept_sparse=True),
    sp.csr_array[np.float64],
)

# `X` and `y`
assert_type(validate_data(clf, X, y), tuple[onp.Array2D[Any], onp.Array1D[Any]])
assert_type(validate_data(clf, X=X_list, y=labels), tuple[onp.Array2D[Any], onp.Array1D[Any]])
assert_type(validate_data(mixin, X_like, y_like), tuple[onp.Array2D[Any], onp.Array1D[Any]])
# this is why `y` can only be `None` as a keyword when only `X` is returned
assert_type(validate_data(clf, X_any, y_any), tuple[onp.Array2D[Any], onp.Array1D[Any]])
assert_type(
    validate_data(
        clf, X, y, flag, False, False, accept_sparse=False, dtype=any_dtypes, ensure_2d=True, allow_nd=False, multi_output=False
    ),
    tuple[onp.Array2D[Any], onp.Array1D[Any]],
)
assert_type(validate_data(clf, X, y, **xy_options), tuple[onp.Array2D[Any], onp.Array1D[Any]])
assert_type(validate_data(mixin, X_list, y=labels, dtype=np.float32), tuple[onp.Array2D[np.float32], onp.Array1D[Any]])
assert_type(
    validate_data(
        clf, X, y, flag, False, False, accept_sparse=False, dtype=np.float32, ensure_2d=True, allow_nd=False, multi_output=False
    ),
    tuple[onp.Array2D[np.float32], onp.Array1D[Any]],
)
assert_type(validate_data(clf, X, y, dtype=X.dtype, **xy_options), tuple[onp.Array2D[np.float64], onp.Array1D[Any]])

assert_type(validate_data(mixin, X_list, y=Y, multi_output=True), tuple[onp.Array2D[Any], _Unknown])
assert_type(
    validate_data(
        est,
        X,
        X_csr,
        flag,
        False,
        False,
        accept_sparse=False,
        dtype=np.float32,
        ensure_2d=True,
        allow_nd=False,
        multi_output=flag,
    ),
    tuple[onp.Array2D[Any], _Unknown],
)
assert_type(validate_data(est, X, Y, dtype=any_dtypes, multi_output=True, **xy_options), tuple[onp.Array2D[Any], _Unknown])

assert_type(validate_data(mixin, X_csr, y=labels, accept_sparse="csr"), tuple[onp.Array2D[Any] | _CSR, onp.Array1D[Any]])
assert_type(
    validate_data(
        clf,
        X_csr,
        y,
        flag,
        False,
        False,
        accept_sparse="csr",
        dtype=np.float64,
        ensure_2d=True,
        allow_nd=False,
        multi_output=False,
    ),
    tuple[onp.Array2D[Any] | _CSR, onp.Array1D[Any]],
)
assert_type(
    validate_data(clf, X_csr, y, accept_sparse="csr", dtype=any_dtypes, **xy_options),
    tuple[onp.Array2D[Any] | _CSR, onp.Array1D[Any]],
)
assert_type(validate_data(mixin, X_csc, y=labels, accept_sparse="csc"), tuple[onp.Array2D[Any] | _CSC, onp.Array1D[Any]])
assert_type(
    validate_data(
        clf,
        X_csc,
        y,
        flag,
        False,
        False,
        accept_sparse="csc",
        dtype=np.float64,
        ensure_2d=True,
        allow_nd=False,
        multi_output=False,
    ),
    tuple[onp.Array2D[Any] | _CSC, onp.Array1D[Any]],
)
assert_type(
    validate_data(clf, X_csc, y, accept_sparse="csc", dtype=any_dtypes, **xy_options),
    tuple[onp.Array2D[Any] | _CSC, onp.Array1D[Any]],
)
assert_type(
    validate_data(mixin, X_csr, y=labels, accept_sparse=["csr", "csc"]), tuple[onp.Array2D[Any] | _CSR | _CSC, onp.Array1D[Any]]
)
assert_type(
    validate_data(
        clf,
        X_csr,
        y,
        flag,
        False,
        False,
        accept_sparse=("csr", "csc"),
        dtype=np.float64,
        ensure_2d=True,
        allow_nd=False,
        multi_output=False,
    ),
    tuple[onp.Array2D[Any] | _CSR | _CSC, onp.Array1D[Any]],
)
assert_type(
    validate_data(clf, X_csr, y, accept_sparse=["csr", "csc"], dtype=any_dtypes, **xy_options),
    tuple[onp.Array2D[Any] | _CSR | _CSC, onp.Array1D[Any]],
)

assert_type(validate_data(mixin, X_csr, labels, accept_sparse=True), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X_coo_int, y, accept_sparse="coo"), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X, y, skip_check_array=flag), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, y, y, ensure_2d=False), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X, y, allow_nd=True), tuple[_Unknown, _Unknown])
assert_type(validate_data(est, X, Y, dtype=np.float32, validate_separately=({}, {})), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X, y, dtype=np.float32, skip_check_array=flag), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X, y, dtype=np.float32, accept_sparse=flag), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X, y, dtype=np.float32, ensure_2d=False), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X, y, dtype=np.float32, allow_nd=True), tuple[_Unknown, _Unknown])
assert_type(validate_data(est, X, Y, multi_output=True, validate_separately=({}, {})), tuple[_Unknown, _Unknown])
assert_type(validate_data(est, X, Y, multi_output=True, skip_check_array=flag), tuple[_Unknown, _Unknown])
assert_type(validate_data(est, X, Y, multi_output=True, accept_sparse=flag), tuple[_Unknown, _Unknown])
assert_type(validate_data(est, X, Y, multi_output=True, ensure_2d=False), tuple[_Unknown, _Unknown])
assert_type(validate_data(est, X, Y, multi_output=True, allow_nd=True), tuple[_Unknown, _Unknown])
assert_type(validate_data(est, X, Y, accept_sparse="csr", validate_separately=({}, {})), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X_csr, y, accept_sparse="csr", skip_check_array=flag), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X_csr, y, accept_sparse="csr", ensure_2d=False), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X_csr, y, accept_sparse="csr", allow_nd=True), tuple[_Unknown, _Unknown])
assert_type(validate_data(est, X_csr, Y, accept_sparse="csr", multi_output=True), tuple[_Unknown, _Unknown])
assert_type(validate_data(est, X, Y, accept_sparse="csc", validate_separately=({}, {})), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X_csc, y, accept_sparse="csc", skip_check_array=flag), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X_csc, y, accept_sparse="csc", ensure_2d=False), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X_csc, y, accept_sparse="csc", allow_nd=True), tuple[_Unknown, _Unknown])
assert_type(validate_data(est, X_csc, Y, accept_sparse="csc", multi_output=True), tuple[_Unknown, _Unknown])
assert_type(validate_data(est, X, Y, accept_sparse=["csr", "csc"], validate_separately=({}, {})), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X_csr, y, accept_sparse=["csr", "csc"], skip_check_array=flag), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X_csr, y, accept_sparse=["csr", "csc"], ensure_2d=False), tuple[_Unknown, _Unknown])
assert_type(validate_data(clf, X_csr, y, accept_sparse=["csr", "csc"], allow_nd=True), tuple[_Unknown, _Unknown])
assert_type(validate_data(est, X_csr, Y, accept_sparse=["csr", "csc"], multi_output=True), tuple[_Unknown, _Unknown])
# the options for `X` and for `y`
assert_type(
    validate_data(est, X, Y, validate_separately=({"dtype": np.float64}, {"ensure_2d": False})), tuple[_Unknown, _Unknown]
)
assert_type(
    validate_data(
        est,
        X_csr,
        Y,
        flag,
        False,
        flag,
        accept_sparse=any_formats,
        dtype=any_dtypes,
        ensure_2d=flag,
        allow_nd=flag,
        multi_output=flag,
        **xy_options,
    ),
    tuple[_Unknown, _Unknown],
)
assert_type(validate_data(mixin, X_list, y=labels, skip_check_array=True), tuple[list[list[float]], list[str]])
assert_type(
    validate_data(clf, X_csr, y, flag, ({}, {}), skip_check_array=True, accept_sparse=True),
    tuple[sp.csr_array[np.float64], onp.Array1D[np.int64]],
)

# only `y`
assert_type(validate_data(mixin, y=y), onp.Array1D[Any])
assert_type(validate_data(clf, X="no_validation", y=labels), onp.Array1D[Any])
assert_type(
    validate_data(
        clf,
        "no_validation",
        y=y,
        reset=flag,
        validate_separately=False,
        skip_check_array=False,
        multi_output=False,
        y_numeric=flag,
        estimator="my model",
    ),
    onp.Array1D[Any],
)
assert_type(validate_data(mixin, y=X_list, multi_output=True), _Unknown)
assert_type(validate_data(est, y=y, skip_check_array=flag), _Unknown)
assert_type(
    validate_data(
        est,
        "no_validation",
        y=Y,
        reset=flag,
        validate_separately=False,
        skip_check_array=flag,
        multi_output=flag,
        y_numeric=flag,
        estimator=est,
    ),
    _Unknown,
)

validate_data(est, X, **some_options)
validate_data(clf, X, y, **some_options)

validate_data()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
validate_data(est)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
validate_data(_estimator=est, X=X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, dtyp=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, force_all_finite=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, reset="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, validate_separately=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, validate_separately=({}, {}))  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, skip_check_array="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, accept_sparse=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, dtype=64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, ensure_2d=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, allow_nd="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, order="c")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, ensure_all_finite="allow_nan")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, ensure_min_samples="2")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, ensure_min_features=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, accept_large_sparse=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, copy=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, force_writeable="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, ensure_non_negative=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# `validate_data` sets this option itself
validate_data(est, X, input_name="X")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# these options are only for `y`
validate_data(est, X, multi_output=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
validate_data(est, X, y_numeric=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

validate_data(clf, X, y, True, False, False, False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, X, y, dtyp=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, X, y, reset="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, X, y, validate_separately=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, X, y, validate_separately=({}, None))  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, X, y, skip_check_array="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, X, y, accept_sparse=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, X, y, dtype=64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, X, y, ensure_2d=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, X, y, allow_nd="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, X, y, multi_output="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, X, y, order="c")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, X, y, y_numeric=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# this option is only for `X`
validate_data(clf, X, y, ensure_non_negative=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

validate_data(clf, y=y, reset="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, y=y, skip_check_array="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, y=y, validate_separately=({}, {}))  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, y=y, multi_output="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
validate_data(clf, y=y, y_numeric=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# these options are not used for `y` alone
validate_data(clf, y=y, dtype=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###
# The other functions that check the data

assert_type(assert_all_finite(X), None)
assert_type(assert_all_finite(X=X_list, allow_nan=flag, estimator_name="my model", input_name="X"), None)
assert_type(assert_all_finite(X_csr, estimator_name=None), None)
assert_type(assert_all_finite(X_csc), None)

assert_all_finite()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
assert_all_finite(X, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
assert_all_finite(est)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
assert_all_finite(X, allow_nan=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
assert_all_finite(X, estimator_name=est)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
assert_all_finite(X, input_name=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(as_float_array(X), onp.ArrayND[np.float32 | np.float64])
assert_type(as_float_array(X=X_list, copy=flag, ensure_all_finite=any_finite), onp.ArrayND[np.float32 | np.float64])
assert_type(as_float_array(X_int, ensure_all_finite=False), onp.ArrayND[np.float32 | np.float64])
# sparse data keep their format, and also their dtype if they are floats
assert_type(as_float_array(X_csr), sp.csr_array[np.float64])
assert_type(as_float_array(X=X_csr_f32, copy=flag, ensure_all_finite=any_finite), sp.csr_matrix[np.float32])
assert_type(as_float_array(X_coo_int), Any)
assert_type(as_float_array(X=S_csc_int, copy=flag, ensure_all_finite=any_finite), Any)

as_float_array()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
as_float_array(X, False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
as_float_array(est)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
as_float_array(X, copy=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
as_float_array(X_csr, copy=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
as_float_array(X_coo_int, copy=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
as_float_array(X, ensure_all_finite="allow_nan")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
as_float_array(X_csr, ensure_all_finite="allow_nan")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
as_float_array(X_coo_int, ensure_all_finite="allow_nan")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

assert_type(check_symmetric(S), onp.Array2D[Any])
assert_type(check_symmetric(array=S, tol=any_number, raise_warning=flag, raise_exception=flag), onp.Array2D[Any])
assert_type(check_symmetric(np.eye(3, dtype=np.int64)), onp.Array2D[Any])
assert_type(check_symmetric(S_csr), sp.csr_matrix[np.float64])
assert_type(check_symmetric(array=S_csr, tol=any_number, raise_warning=flag, raise_exception=flag), sp.csr_matrix[np.float64])
assert_type(check_symmetric(S_csc_int), Any)
assert_type(check_symmetric(array=S_coo_int, tol=any_number, raise_warning=flag, raise_exception=flag), Any)

check_symmetric()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_symmetric(S, 1e-8)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# unlike the other functions, this one needs an array
check_symmetric([[0.0, 1.0], [1.0, 0.0]])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_symmetric(S, tol="0.1")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_symmetric(S_csr, tol="0.1")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_symmetric(S_csc_int, tol="0.1")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_symmetric(S, raise_warning=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_symmetric(S_csr, raise_warning=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_symmetric(S_csc_int, raise_warning=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_symmetric(S, raise_exception="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_symmetric(S_csr, raise_exception="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_symmetric(S_csc_int, raise_exception="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

assert_type(check_consistent_length(X, X_csr, y, labels, None), None)
assert_type(check_consistent_length(), None)

check_consistent_length(X, y=y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

assert_type(indexable(X, X_csc, labels, None), list[Any])
assert_type(indexable(), list[Any])
assert_type(_make_indexable(X_csc), Any)
assert_type(_make_indexable(iterable=labels), Any)

indexable(X, y=y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
_make_indexable()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

assert_type(check_non_negative(X, "my model"), None)
assert_type(check_non_negative(X=X_csr, whom="my model"), None)
assert_type(check_non_negative(X_csc, "my model"), None)
assert_type(check_non_negative(X_list, whom="my model"), None)

check_non_negative(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
check_non_negative(est, "my model")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_non_negative(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# Estimators

assert_type(check_is_fitted(est), None)
assert_type(check_is_fitted(mixin), None)
assert_type(check_is_fitted(estimator=clf, attributes="coef_", msg="Call `fit` first.", all_or_any=any), None)
assert_type(check_is_fitted(clf, ["coef_", "intercept_"], msg=None, all_or_any=all), None)
assert_type(check_is_fitted(clf, any_attributes), None)
assert_type(_is_fitted(est), bool)
assert_type(_is_fitted(estimator=clf, attributes=["coef_", "intercept_"], all_or_any=any), bool)
assert_type(_is_fitted(mixin, any_attributes, all), bool)

check_is_fitted()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
check_is_fitted(clf, {"coef_"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_is_fitted(clf, "coef_", "Call `fit` first.")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
check_is_fitted(clf, msg=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_is_fitted(clf, "coef_", all_or_any="any")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_is_fitted()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_is_fitted(clf, {"coef_"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_is_fitted(clf, "coef_", "any")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(has_fit_parameter(clf, "sample_weight"), bool)
assert_type(has_fit_parameter(estimator=mixin, parameter="sample_weight"), bool)

has_fit_parameter(clf)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
has_fit_parameter(clf, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# this returns a function for `available_if`
assert_type(_estimator_has("predict"), Callable[[object], Any])
assert_type(_estimator_has(attr="predict", delegates=("final_estimator_", "final_estimator")), Callable[[object], Any])

_estimator_has()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_estimator_has("predict", ("final_estimator",))  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
_estimator_has(["predict"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_estimator_has("predict", delegates=["final_estimator"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_check_response_method(clf, "predict"), MethodType)
assert_type(_check_response_method(estimator=clf, response_method=["decision_function", "predict"]), MethodType)
assert_type(_check_response_method(clf, ("predict_proba", "predict")), MethodType)
assert_type(_check_response_method(mixin, "scale"), MethodType)

_check_response_method(clf)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_response_method(clf, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_check_estimator_name(est), str | None)
assert_type(_check_estimator_name(estimator="my model"), str | None)
assert_type(_check_estimator_name(None), str | None)

_check_estimator_name()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

# the names of the columns, which a dataframe has
names: onp.Array1D[np.object_]
assert_type(_get_feature_names(X), onp.Array1D[np.object_] | None)
assert_type(_get_feature_names(X=X_any), onp.Array1D[np.object_] | None)
assert_type(_get_feature_names(X_list), onp.Array1D[np.object_] | None)
assert_type(_check_feature_names_in(est), onp.Array1D[np.object_])
assert_type(
    _check_feature_names_in(estimator=mixin, input_features=["a", "b", "c"], generate_names=True), onp.Array1D[np.object_]
)
assert_type(_check_feature_names_in(est, any_names), onp.Array1D[np.object_])
assert_type(_check_feature_names_in(est, generate_names=False), onp.Array1D[np.object_] | None)
assert_type(
    _check_feature_names_in(estimator=mixin, input_features=any_names, generate_names=flag), onp.Array1D[np.object_] | None
)
assert_type(_generate_get_feature_names_out(est, 2), onp.Array1D[np.object_])
assert_type(
    _generate_get_feature_names_out(estimator=mixin, n_features_out=np_int, input_features=any_names), onp.Array1D[np.object_]
)
assert_type(_check_feature_names(est, X, reset=True), None)
assert_type(_check_feature_names(estimator=mixin, X=X_list, reset=flag), None)
assert_type(_check_n_features(est, X, True), None)
assert_type(_check_n_features(estimator=mixin, X=X_list, reset=flag), None)

_get_feature_names()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_feature_names_in()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_check_feature_names_in(est, None, False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_check_feature_names_in(est, [1, 2, 3])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_feature_names_in(est, generate_names=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_generate_get_feature_names_out(est)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_generate_get_feature_names_out(est, "2")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_generate_get_feature_names_out(est, 2, [1, 2, 3])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_feature_names(est, X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_feature_names(est, X, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
_check_feature_names(est, X, reset="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_n_features(est, X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_n_features(est, X, "yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The parameters of an estimator

random_state: np.random.RandomState
rng: np.random.Generator
assert_type(check_random_state(None), np.random.RandomState)
assert_type(check_random_state(0), np.random.RandomState)
assert_type(check_random_state(seed=np_int), np.random.RandomState)
assert_type(check_random_state(random_state), np.random.RandomState)

check_random_state()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
check_random_state(rng)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_random_state(0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_random_state("0")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# this returns the parameter itself
assert_type(check_scalar(alpha, "alpha", float), float)
assert_type(
    check_scalar(x=np_int, name="n_jobs", target_type=(int, np.integer), min_val=1, max_val=np_float, include_boundaries="left"),
    np.int64,
)
assert_type(check_scalar(alpha, "alpha", (int, float), min_val=-0.5, max_val=np_int, include_boundaries="right"), float)
assert_type(check_scalar(alpha, "alpha", float, min_val=0, max_val=1.5, include_boundaries="neither"), float)
assert_type(check_scalar(np_float, "tol", np.floating, min_val=any_number, max_val=any_number), np.float32)
assert_type(check_scalar(format_name, "format", str, min_val=None, max_val=None, include_boundaries="both"), str)

check_scalar(alpha, "alpha")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
check_scalar(alpha, "alpha", float, 0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
check_scalar(alpha, None, float)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_scalar(alpha, "alpha", [int, float])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_scalar(alpha, "alpha", "float")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_scalar(alpha, "alpha", float, min_val="0")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_scalar(alpha, "alpha", float, max_val="1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_scalar(alpha, "alpha", float, min_val=0, max_val=1, include_boundaries="all")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

cache_dir: str
assert_type(check_memory(memory), _Memory)
assert_type(check_memory(memory=memory), _Memory)
# a `joblib.Memory`, which has no types
assert_type(check_memory(None), Any)
assert_type(check_memory(memory=cache_dir), Any)

check_memory()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_memory(Path("cache"))  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_memory(True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

fit_params: Mapping[str, object]
assert_type(_check_method_params(X, {"sample_weight": weights}), dict[str, Any])
assert_type(_check_method_params(X=X, params=fit_params, indices=[0, 1, 2]), dict[str, Any])
assert_type(_check_method_params(X_list, {}, y), dict[str, Any])
assert_type(_check_method_params(X, fit_params, None), dict[str, Any])

_check_method_params(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_method_params(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_method_params(X, [("sample_weight", weights)])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_method_params(X, fit_params, ["a", "b"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the weights are floats, unless `force_float_dtype` is turned off
assert_type(_check_sample_weight(None, X), onp.Array1D[np.float32 | np.float64])
assert_type(
    _check_sample_weight(
        sample_weight=weights,
        X=X_csr,
        dtype=any_dtype,
        force_float_dtype=True,
        ensure_non_negative=flag,
        ensure_same_device=flag,
        copy=flag,
        allow_all_zero_weights=flag,
    ),
    onp.Array1D[np.float32 | np.float64],
)
assert_type(_check_sample_weight(0.5, X, dtype=np.int64), onp.Array1D[np.float32 | np.float64])
assert_type(_check_sample_weight(weights_int, X, dtype="float32"), onp.Array1D[np.float32 | np.float64])
assert_type(_check_sample_weight(weights_int, X_list, dtype=float), onp.Array1D[np.float32 | np.float64])
assert_type(_check_sample_weight([0.5, 1.5], [[1.0], [2.0]], dtype=np.float32), onp.Array1D[np.float32])
assert_type(
    _check_sample_weight(
        sample_weight=None,
        X=X,
        dtype=X.dtype,
        force_float_dtype=flag,
        ensure_non_negative=flag,
        ensure_same_device=flag,
        copy=flag,
        allow_all_zero_weights=flag,
    ),
    onp.Array1D[np.float64],
)
assert_type(_check_sample_weight([1, 2], [[1.0], [2.0]], force_float_dtype=False), onp.Array1D[Any])
assert_type(_check_sample_weight(weights_int, X, dtype=np.int64, force_float_dtype=False), onp.Array1D[Any])
assert_type(
    _check_sample_weight(
        sample_weight=weights_int,
        X=X,
        dtype=any_dtype,
        force_float_dtype=flag,
        ensure_non_negative=flag,
        ensure_same_device=flag,
        copy=flag,
        allow_all_zero_weights=flag,
    ),
    onp.Array1D[Any],
)

_check_sample_weight(weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_check_sample_weight(weights, X, np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_check_sample_weight(weights, X, dtype=64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_check_sample_weight(weights, X, force_float_dtype=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_check_sample_weight(weights, X, ensure_non_negative=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_check_sample_weight(weights, X, ensure_same_device=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_check_sample_weight(weights, X, copy=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_check_sample_weight(weights, X, allow_all_zero_weights="no")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

assert_type(_check_pos_label_consistency(None, y), int)
assert_type(_check_pos_label_consistency(pos_label=None, y_true=[0, 1]), int)
assert_type(_check_pos_label_consistency(format_name, labels), str)
assert_type(_check_pos_label_consistency(pos_label=np_int, y_true=y), np.int64)

_check_pos_label_consistency(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_check_pos_label_consistency(None, labels, True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_check_pos_label_consistency([1], y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_check_pos_label_consistency(None, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_check_pos_label_consistency(np_int, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

# the features are given by a mask, by their indices, or by their names
mask: onp.Array1D[np.bool]
unsigned: onp.Array1D[np.uint8]
assert_type(_check_categorical_features(X, None), onp.Array1D[np.bool] | None)
assert_type(_check_categorical_features(X_list, None), onp.Array1D[np.bool] | None)
assert_type(_check_categorical_features(X=X_any, categorical_features="from_dtype"), onp.Array1D[np.bool] | None)
assert_type(_check_categorical_features(X, [True, False, False]), onp.Array1D[np.bool] | None)
assert_type(_check_categorical_features(X, [0, 1]), onp.Array1D[np.bool] | None)
assert_type(_check_categorical_features(X_any, ["a", "b"]), onp.Array1D[np.bool] | None)
assert_type(_check_categorical_features(X, mask), onp.Array1D[np.bool] | None)
assert_type(_check_categorical_features(X, np.array([0, 1])), onp.Array1D[np.bool] | None)
assert_type(_check_categorical_features(X_any, names), onp.Array1D[np.bool] | None)
assert_type(_check_categorical_features(X_any, np.array(["a", "b"])), onp.Array1D[np.bool] | None)

# there is no default, although one is documented
_check_categorical_features(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_categorical_features(X, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_categorical_features(X, [0.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_categorical_features(X, unsigned)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

constraints: dict[str, int] | None
assert_type(_check_monotonic_cst(est), onp.Array1D[np.int8])
assert_type(_check_monotonic_cst(estimator=est, monotonic_cst=[1, 0, -1]), onp.Array1D[np.int8])
assert_type(_check_monotonic_cst(est, np.array([1, 0, -1])), onp.Array1D[np.int8])
assert_type(_check_monotonic_cst(est, {"a": 1, "b": np_int}), onp.Array1D[np.int8])
assert_type(_check_monotonic_cst(mixin, constraints), onp.Array1D[np.int8])

_check_monotonic_cst()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_monotonic_cst(est, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_monotonic_cst(est, {"a": "increasing"})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]

###
# The other private functions

eigenvalues: onp.Array1D[np.float32]
assert_type(_check_psd_eigenvalues(eigenvalues), onp.Array1D[npc.floating | npc.integer])
assert_type(_check_psd_eigenvalues(lambdas=[5, 1], enable_warnings=True), onp.Array1D[npc.floating | npc.integer])
assert_type(_check_psd_eigenvalues([5 + 0j, 1.5], False), onp.Array1D[npc.floating | npc.integer])

_check_psd_eigenvalues()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_psd_eigenvalues(5.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_psd_eigenvalues(["a"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_psd_eigenvalues(eigenvalues, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_allclose_dense_sparse(X, X_list), bool)
assert_type(_allclose_dense_sparse(x=X_list, y=X, rtol=any_number, atol=any_number), bool)
assert_type(_allclose_dense_sparse(X_csr, X_csc), bool)
assert_type(_allclose_dense_sparse(x=X_csc, y=X_csr, rtol=any_number, atol=any_number), bool)

_allclose_dense_sparse(X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_allclose_dense_sparse(X, X_csr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_allclose_dense_sparse(X_csr, X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_allclose_dense_sparse(X, X, "0.1")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_allclose_dense_sparse(X_csr, X_csr, "0.1")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_allclose_dense_sparse(X, X, atol="0.1")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_allclose_dense_sparse(X_csr, X_csr, atol="0.1")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

iterator: Iterator[int]
assert_type(_to_object_array(labels), onp.Array1D[np.object_])
assert_type(_to_object_array(sequence=(X, "a", None)), onp.Array1D[np.object_])
assert_type(_to_object_array(y), onp.Array1D[np.object_])

_to_object_array()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_to_object_array(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_to_object_array(iterator)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_num_samples(X), int)
assert_type(_num_samples(x=labels), int)
assert_type(_num_features(X), int)
assert_type(_num_features(X=X_list), int)
assert_type(_is_arraylike(X), bool)
assert_type(_is_arraylike(x=alpha), bool)
assert_type(_is_arraylike_not_scalar(X), bool)
assert_type(_is_arraylike_not_scalar(array=alpha), bool)
assert_type(_nw_is_into_df_or_series(X), bool)
assert_type(_nw_is_into_df_or_series(x=X_list), bool)
assert_type(_is_extension_array_dtype(X), bool)
assert_type(_is_extension_array_dtype(array=X_list), bool)
assert_type(_is_pandas_string_dtype(X.dtype), bool)
assert_type(_is_pandas_string_dtype(dtype=X.dtype), bool)
assert_type(_pandas_dtype_needs_early_conversion(X.dtype), bool)
assert_type(_pandas_dtype_needs_early_conversion(pd_dtype=X.dtype), bool)
assert_type(_ensure_no_complex_data(X), None)
assert_type(_ensure_no_complex_data(array=X_list), None)

_num_samples()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_num_features()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_is_arraylike()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_is_arraylike_not_scalar()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_nw_is_into_df_or_series()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_is_extension_array_dtype()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_is_pandas_string_dtype()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_pandas_dtype_needs_early_conversion()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_ensure_no_complex_data()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

assert_type(_assert_all_finite(X), None)
assert_type(_assert_all_finite(X, True, X.dtype, "my model", "X"), None)
assert_type(_assert_all_finite(X=X_list, allow_nan=False, msg_dtype=None, estimator_name=None, input_name="X"), None)
assert_type(_assert_all_finite_element_wise(X, xp=xp, allow_nan=True), None)
assert_type(
    _assert_all_finite_element_wise(X=X, xp=xp, allow_nan=False, msg_dtype=X.dtype, estimator_name="my model", input_name="X"),
    None,
)
assert_type(_assert_all_finite_element_wise(y, xp=xp, allow_nan=False, estimator_name=None), None)

_assert_all_finite()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_assert_all_finite(est)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_assert_all_finite(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_assert_all_finite(X, estimator_name=est)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_assert_all_finite(X, input_name=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_assert_all_finite_element_wise(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_assert_all_finite_element_wise(X, xp=xp)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_assert_all_finite_element_wise(X, xp, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
_assert_all_finite_element_wise(X_list, xp=xp, allow_nan=False)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_assert_all_finite_element_wise(X, xp="numpy", allow_nan=False)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_assert_all_finite_element_wise(X, xp=xp, allow_nan=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_assert_all_finite_element_wise(X, xp=xp, allow_nan=False, estimator_name=est)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_assert_all_finite_element_wise(X, xp=xp, allow_nan=False, input_name=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_check_large_sparse(X_csr), None)
assert_type(_check_large_sparse(X=X_csc, accept_large_sparse=flag), None)

_check_large_sparse()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_large_sparse(X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_large_sparse(X_csr, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_ensure_sparse_format(X_csr, "csc", None, False, True, True), Any)
assert_type(_ensure_sparse_format(X_csr, ["csr", "csc"], np.float32, True, "allow-nan", False, "my model", "X"), Any)
assert_type(
    _ensure_sparse_format(
        sparse_container=X_csc,
        accept_sparse=any_formats,
        dtype=any_dtype,
        copy=flag,
        ensure_all_finite=any_finite,
        accept_large_sparse=flag,
        estimator_name=None,
        input_name="X",
    ),
    Any,
)

_ensure_sparse_format(X_csr, True, None, False, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_ensure_sparse_format(X, True, None, False, True, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ensure_sparse_format(X_csr, None, None, False, True, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ensure_sparse_format(X_csr, True, 64, False, True, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ensure_sparse_format(X_csr, True, None, None, True, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ensure_sparse_format(X_csr, True, None, False, "allow_nan", True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ensure_sparse_format(X_csr, True, None, False, True, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ensure_sparse_format(X_csr, True, None, False, True, True, est)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ensure_sparse_format(X_csr, True, None, False, True, True, None, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# a decorator, with or without arguments
func: Callable[[int, str], bool]
assert_type(_deprecate_positional_args(func), Callable[[int, str], bool])
assert_type(_deprecate_positional_args(func=func, version="1.12"), Callable[[int, str], bool])
assert_type(_deprecate_positional_args(version="1.12")(func), Callable[[int, str], bool])
assert_type(_deprecate_positional_args()(func), Callable[[int, str], bool])
assert_type(_deprecate_positional_args(None)(func), Callable[[int, str], bool])

_deprecate_positional_args(1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_deprecate_positional_args(func, "1.12")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_deprecate_positional_args(func, version=1.12)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_deprecate_positional_args(version=1.12)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_deprecate_positional_args()(1)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
