from collections.abc import Callable, Iterable, Mapping, Sequence
from types import MethodType, ModuleType
from typing import Any, Final, Literal, Protocol, TypedDict, Unpack, overload, type_check_only

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Float, Int, Label, Sparse, ToLabel1D, ToRandomState, ToStr1D

###
# The options

# A scalar type of numpy or a dtype, which is then the dtype of the result
type _ToDType[ScalarT: np.generic] = type[ScalarT] | np.dtype[ScalarT]
# Any other dtype, for which the dtype of the result is not described: a type of Python, the name of a dtype, or `None`
type _ToOtherDType = type[Any] | np.dtype[Any] | str | None
# The same, "numeric", or a list of types: the data keep their dtype if it is in the list, or else get the first one
# NOTE: A list of types does not tell the dtype of the result here, because the type-checkers do not agree on the type of
# `[np.float64, np.float32]`. For some of them, the result would be an array that cannot be used in a calculation.
type _ToDTypes = _ToOtherDType | list[Any] | tuple[Any, ...]

# The formats for sparse data: `False` for none, `True` for all, or their names
type _ToFormats = bool | str | list[str] | tuple[str, ...]
# Both of the compressed formats, e.g. `["csr", "csc"]`
type _ToCompressed = list[Literal["csr", "csc"]] | tuple[Literal["csr", "csc"], ...]

type _ToFinite = bool | Literal["allow-nan"]
# The name of an attribute or of a method, or several names
type _ToNames = str | list[str] | tuple[str, ...]

# The options that `validate_data` passes on to `check_array` or `check_X_y`, without those that its overloads look at
# NOTE: The `input_name` of `check_array` is missing, because `validate_data` sets it itself.
@type_check_only
class _CheckOptions(TypedDict, total=False):
    accept_large_sparse: bool
    order: Literal["F", "C"] | None
    copy: bool
    force_writeable: bool
    ensure_all_finite: _ToFinite
    ensure_min_samples: Int
    ensure_min_features: Int
    estimator: object

@type_check_only
class _CheckArrayOptions(_CheckOptions, total=False):
    ensure_non_negative: bool

@type_check_only
class _CheckXyOptions(_CheckOptions, total=False):
    y_numeric: bool

###
# The data and the results

# Sparse data of floats, which keep their type when all others are converted to floats
type _SparseFloat = sp.spmatrix[np.float32 | np.float64] | sp.sparray[np.float32 | np.float64]
# Sparse data with any numbers
# NOTE: This is `Sparse` with its scalar types written out. An overload with `Sparse` itself would never be used after one with
# `_SparseFloat`, because `Sparse` stands for `spmatrix[Any] | sparray[Any]`.
type _SparseNumber = sp.spmatrix[npc.number | np.bool] | sp.sparray[npc.number | np.bool]

# Sparse results: a sparse matrix if the data were one, or else a sparse array
type _CSR = sp.csr_matrix[Any] | sp.csr_array[Any]
type _CSC = sp.csc_matrix[Any] | sp.csc_array[Any]

# An object with the interface of `joblib.Memory`
@type_check_only
class _HasCache(Protocol):
    def cache(self, /, *args: Any, **kwargs: Any) -> Any: ...

###
# NOTE: The data of most of these functions are an `object`, like in the documentation of `check_array`: they are called to
# find out whether the data are valid, and raise an exception if they are not.
# NOTE: An estimator is an `object` as well, and not an `Estimator`. `check_is_fitted(self)` and `validate_data(self, X)` are
# often called by a mixin, which has no `fit` itself.
# NOTE: `Sparse` is only used for arguments. It has no attributes, not even a `shape`, so that nothing could be done with a
# result of that type.

FLOAT_DTYPES: Final[tuple[type[np.float64], type[np.float32], type[np.float16]]] = ...

def _nw_is_into_df_or_series(x: object) -> bool: ...

# NOTE: This is a decorator, with or without arguments. The function that it returns also accepts the keyword-only
# parameters by position, with a `FutureWarning`, which is not described here.
# NOTE: `version` is documented as a `callable`, but it is the number of a version.
@overload
def _deprecate_positional_args[FuncT: Callable[..., object]](func: FuncT, *, version: str = "1.3") -> FuncT: ...
@overload
def _deprecate_positional_args[FuncT: Callable[..., object]](
    func: None = None, *, version: str = "1.3"
) -> Callable[[FuncT], FuncT]: ...

# NOTE: `msg_dtype` is only printed in the error message.
def _assert_all_finite(
    X: npt.ArrayLike, allow_nan: bool = False, msg_dtype: object = None, estimator_name: str | None = None, input_name: str = ""
) -> None: ...

# NOTE: `xp` is the array namespace of `X`, e.g. `numpy`.
def _assert_all_finite_element_wise(
    X: onp.ArrayND[Any],
    *,
    xp: ModuleType,
    allow_nan: bool,
    msg_dtype: object = None,
    estimator_name: str | None = None,
    input_name: str = "",
) -> None: ...
def assert_all_finite(
    X: npt.ArrayLike | Sparse, *, allow_nan: bool = False, estimator_name: str | None = None, input_name: str = ""
) -> None: ...

# NOTE: Sparse data keep their format. The dtype is `float64`, or `float32` for `float32` and for small integers.
@overload  # sparse floats
def as_float_array[SparseT: _SparseFloat](X: SparseT, *, copy: bool = True, ensure_all_finite: _ToFinite = True) -> SparseT: ...
@overload  # sparse
def as_float_array(X: _SparseNumber, *, copy: bool = True, ensure_all_finite: _ToFinite = True) -> Any: ...
@overload  # dense
def as_float_array(
    X: npt.ArrayLike, *, copy: bool = True, ensure_all_finite: _ToFinite = True
) -> onp.ArrayND[np.float32 | np.float64]: ...

#
def _is_arraylike(x: object) -> bool: ...
def _is_arraylike_not_scalar(array: object) -> bool: ...
def _num_features(X: object) -> int: ...
def _num_samples(x: object) -> int: ...

# NOTE: `None` or the path of a directory gives a `joblib.Memory`. That is `Any` here, because joblib has no types.
@overload
def check_memory[MemoryT: _HasCache](memory: MemoryT) -> MemoryT: ...
@overload
def check_memory(memory: str | None) -> Any: ...

# NOTE: An argument that is `None` is skipped.
def check_consistent_length(*arrays: object) -> None: ...

# NOTE: What can be indexed is returned as it is, like a list, an array, a dataframe or `None`. Sparse data are converted to
# the CSR format, and other iterables to an array. `indexable` returns a list with such an item for each of its arguments.
def _make_indexable(iterable: object) -> Any: ...
def indexable(*iterables: object) -> list[Any]: ...

# NOTE: This returns sparse data in one of the formats of `accept_sparse`.
def _ensure_sparse_format(
    sparse_container: Sparse,
    accept_sparse: _ToFormats,
    dtype: _ToOtherDType,
    copy: bool,
    ensure_all_finite: _ToFinite,
    accept_large_sparse: bool,
    estimator_name: str | None = None,
    input_name: str = "",
) -> Any: ...

#
def _ensure_no_complex_data(array: object) -> None: ...
def _check_estimator_name(estimator: object) -> str | None: ...
def _pandas_dtype_needs_early_conversion(pd_dtype: object) -> bool: ...
def _is_pandas_string_dtype(dtype: object) -> bool: ...
def _is_extension_array_dtype(array: object) -> bool: ...

# NOTE: The result is an array, or sparse data if `accept_sparse` allows them. The overloads look at these options:
# - `accept_sparse`: with "csr", "csc" or a list of the two, the format of sparse data is known. With any other format or
#   `True`, sparse data are left to the `Any` of the result. They can then be used like an array.
# - `ensure_2d` and `allow_nd`: the array has two dimensions, unless one of these options is set.
# - `dtype`: the scalar type of the array, if it is one of numpy. For sparse data, it is always `Any`.
@overload  # an array, the dtype is known
def check_array[ScalarT: np.generic](
    array: object,
    accept_sparse: Literal[False] = False,
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDType[ScalarT],
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_non_negative: bool = False,
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    estimator: object = None,
    input_name: str = "",
) -> onp.Array2D[ScalarT]: ...
@overload  # an array (default)
def check_array(
    array: object,
    accept_sparse: Literal[False] = False,
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDTypes = "numeric",
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_non_negative: bool = False,
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    estimator: object = None,
    input_name: str = "",
) -> onp.Array2D[Any]: ...
@overload  # an array of any shape, the dtype is known
def check_array[ScalarT: np.generic](
    array: object,
    accept_sparse: Literal[False] = False,
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDType[ScalarT],
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_non_negative: bool = False,
    ensure_2d: bool = True,
    allow_nd: bool = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    estimator: object = None,
    input_name: str = "",
) -> onp.ArrayND[ScalarT]: ...
@overload  # an array of any shape
def check_array(
    array: object,
    accept_sparse: Literal[False] = False,
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDTypes = "numeric",
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_non_negative: bool = False,
    ensure_2d: bool = True,
    allow_nd: bool = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    estimator: object = None,
    input_name: str = "",
) -> onp.ArrayND[Any]: ...
@overload  # an array or CSR
def check_array(
    array: object,
    accept_sparse: Literal["csr"],
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDTypes = "numeric",
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_non_negative: bool = False,
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    estimator: object = None,
    input_name: str = "",
) -> onp.Array2D[Any] | _CSR: ...
@overload  # an array or CSC
def check_array(
    array: object,
    accept_sparse: Literal["csc"],
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDTypes = "numeric",
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_non_negative: bool = False,
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    estimator: object = None,
    input_name: str = "",
) -> onp.Array2D[Any] | _CSC: ...
@overload  # an array, CSR or CSC
def check_array(
    array: object,
    accept_sparse: _ToCompressed,
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDTypes = "numeric",
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_non_negative: bool = False,
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    estimator: object = None,
    input_name: str = "",
) -> onp.Array2D[Any] | _CSR | _CSC: ...
@overload  # anything else
def check_array(
    array: object,
    accept_sparse: _ToFormats = False,
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDTypes = "numeric",
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_non_negative: bool = False,
    ensure_2d: bool = True,
    allow_nd: bool = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    estimator: object = None,
    input_name: str = "",
) -> onp.ArrayND[Any] | Any: ...

#
def _check_large_sparse(X: Sparse, accept_large_sparse: bool = False) -> None: ...

# NOTE: The overloads look at the same options as those of `check_array`, and at `multi_output`: without it, `y` has one
# dimension. With it, `y` can also be an array with two dimensions, or a CSR matrix, which is left to the `Any`.
@overload  # an array, the dtype is known
def check_X_y[ScalarT: np.generic](
    X: object,
    y: object,
    accept_sparse: Literal[False] = False,
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDType[ScalarT],
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    multi_output: Literal[False] = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    y_numeric: bool = False,
    estimator: object = None,
) -> tuple[onp.Array2D[ScalarT], onp.Array1D[Any]]: ...
@overload  # an array (default)
def check_X_y(
    X: object,
    y: object,
    accept_sparse: Literal[False] = False,
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDTypes = "numeric",
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    multi_output: Literal[False] = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    y_numeric: bool = False,
    estimator: object = None,
) -> tuple[onp.Array2D[Any], onp.Array1D[Any]]: ...
@overload  # an array, several outputs
def check_X_y(
    X: object,
    y: object,
    accept_sparse: Literal[False] = False,
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDTypes = "numeric",
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    multi_output: bool,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    y_numeric: bool = False,
    estimator: object = None,
) -> tuple[onp.Array2D[Any], onp.ArrayND[Any] | Any]: ...
@overload  # an array or CSR
def check_X_y(
    X: object,
    y: object,
    accept_sparse: Literal["csr"],
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDTypes = "numeric",
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    multi_output: Literal[False] = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    y_numeric: bool = False,
    estimator: object = None,
) -> tuple[onp.Array2D[Any] | _CSR, onp.Array1D[Any]]: ...
@overload  # an array or CSC
def check_X_y(
    X: object,
    y: object,
    accept_sparse: Literal["csc"],
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDTypes = "numeric",
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    multi_output: Literal[False] = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    y_numeric: bool = False,
    estimator: object = None,
) -> tuple[onp.Array2D[Any] | _CSC, onp.Array1D[Any]]: ...
@overload  # an array, CSR or CSC
def check_X_y(
    X: object,
    y: object,
    accept_sparse: _ToCompressed,
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDTypes = "numeric",
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    multi_output: Literal[False] = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    y_numeric: bool = False,
    estimator: object = None,
) -> tuple[onp.Array2D[Any] | _CSR | _CSC, onp.Array1D[Any]]: ...
@overload  # anything else
def check_X_y(
    X: object,
    y: object,
    accept_sparse: _ToFormats = False,
    *,
    accept_large_sparse: bool = True,
    dtype: _ToDTypes = "numeric",
    order: Literal["F", "C"] | None = None,
    copy: bool = False,
    force_writeable: bool = False,
    ensure_all_finite: _ToFinite = True,
    ensure_2d: bool = True,
    allow_nd: bool = False,
    multi_output: bool = False,
    ensure_min_samples: Int = 1,
    ensure_min_features: Int = 1,
    y_numeric: bool = False,
    estimator: object = None,
) -> tuple[onp.ArrayND[Any] | Any, onp.ArrayND[Any] | Any]: ...

# NOTE: `y` is the one of `check_X_y`.
@overload
def _check_y(
    y: object, multi_output: Literal[False] = False, y_numeric: bool = False, estimator: object = None
) -> onp.Array1D[Any]: ...
@overload
def _check_y(y: object, multi_output: bool, y_numeric: bool = False, estimator: object = None) -> onp.ArrayND[Any] | Any: ...

# NOTE: `device` is only used for the arrays of other libraries.
@overload
def column_or_1d[ScalarT: np.generic](
    y: object, *, dtype: _ToDType[ScalarT], input_name: str = "y", warn: bool = False, device: object = None
) -> onp.Array1D[ScalarT]: ...
@overload
def column_or_1d(
    y: object, *, dtype: _ToOtherDType = None, input_name: str = "y", warn: bool = False, device: object = None
) -> onp.Array1D[Any]: ...

# NOTE: A `numpy.random.Generator` raises a `ValueError`.
def check_random_state(seed: ToRandomState | None) -> np.random.RandomState: ...
def has_fit_parameter(estimator: object, parameter: str) -> bool: ...

# NOTE: Unlike the functions above, this one does not accept a list. It returns the data as they are if they are symmetric, or
# else the average with their transpose. Then integers become floats.
@overload  # sparse floats
def check_symmetric[SparseT: _SparseFloat](
    array: SparseT, *, tol: Float = 1e-10, raise_warning: bool = True, raise_exception: bool = False
) -> SparseT: ...
@overload  # sparse
def check_symmetric(
    array: _SparseNumber, *, tol: Float = 1e-10, raise_warning: bool = True, raise_exception: bool = False
) -> Any: ...
@overload  # dense
def check_symmetric(
    array: onp.ArrayND[Any], *, tol: Float = 1e-10, raise_warning: bool = True, raise_exception: bool = False
) -> onp.Array2D[Any]: ...

# NOTE: `all_or_any` is one of the functions `all` and `any`. It is `all` by default.
def _is_fitted(
    estimator: object, attributes: _ToNames | None = None, all_or_any: Callable[[Iterable[object]], bool] = ...
) -> bool: ...
def check_is_fitted(
    estimator: object,
    attributes: _ToNames | None = None,
    *,
    msg: str | None = None,
    all_or_any: Callable[[Iterable[object]], bool] = ...,
) -> None: ...

# NOTE: This returns a function for `available_if`. It returns the attribute of the first delegate that the object has.
def _estimator_has(attr: str, *, delegates: tuple[str, ...] = ("estimator_", "estimator")) -> Callable[[object], Any]: ...
def check_non_negative(X: npt.ArrayLike | Sparse, whom: str) -> None: ...

# NOTE: This returns `x` itself.
def check_scalar[T](
    x: T,
    name: str,
    target_type: type[Any] | tuple[type[Any], ...],
    *,
    min_val: Float | None = None,
    max_val: Float | None = None,
    include_boundaries: Literal["left", "right", "both", "neither"] = "both",
) -> T: ...

# NOTE: The eigenvalues can be complex numbers, whose imaginary parts are removed. Integers stay integers.
def _check_psd_eigenvalues(
    lambdas: onp.ToComplex1D, enable_warnings: bool = False
) -> onp.Array1D[npc.floating | npc.integer]: ...

# NOTE: This returns an array of ones for `None`, and an array that repeats the number for a number.
# NOTE: Weights that are not `float32` or `float64` are converted to `float64`, and so is every other `dtype`. Only
# `force_float_dtype=False` keeps them.
@overload  # the dtype is known
def _check_sample_weight[ScalarT: np.float32 | np.float64](
    sample_weight: object,
    X: object,
    *,
    dtype: _ToDType[ScalarT],
    force_float_dtype: bool = True,
    ensure_non_negative: bool = False,
    ensure_same_device: bool = True,
    copy: bool = False,
    allow_all_zero_weights: bool = False,
) -> onp.Array1D[ScalarT]: ...
@overload  # floats (default)
def _check_sample_weight(
    sample_weight: object,
    X: object,
    *,
    dtype: _ToOtherDType = None,
    force_float_dtype: Literal[True] = True,
    ensure_non_negative: bool = False,
    ensure_same_device: bool = True,
    copy: bool = False,
    allow_all_zero_weights: bool = False,
) -> onp.Array1D[np.float32 | np.float64]: ...
@overload  # any dtype
def _check_sample_weight(
    sample_weight: object,
    X: object,
    *,
    dtype: _ToOtherDType = None,
    force_float_dtype: bool,
    ensure_non_negative: bool = False,
    ensure_same_device: bool = True,
    copy: bool = False,
    allow_all_zero_weights: bool = False,
) -> onp.Array1D[Any]: ...

# NOTE: Both are dense, or both are sparse: a mix of the two raises a `ValueError`.
@overload
def _allclose_dense_sparse(x: npt.ArrayLike, y: npt.ArrayLike, rtol: Float = 1e-7, atol: Float = 1e-9) -> bool: ...
@overload
def _allclose_dense_sparse(x: Sparse, y: Sparse, rtol: Float = 1e-7, atol: Float = 1e-9) -> bool: ...

# NOTE: This returns the first of the methods that the estimator has. scikit-learn also uses the `__name__` of the result.
def _check_response_method(estimator: object, response_method: _ToNames) -> MethodType: ...
def _check_method_params(X: object, params: Mapping[str, Any], indices: onp.ToInt1D | None = None) -> dict[str, Any]: ...

# NOTE: This returns the names of the columns of a dataframe if they are strings, and `None` for everything else.
def _get_feature_names(X: object) -> onp.Array1D[np.object_] | None: ...

# NOTE: Without names, this returns "x0", "x1", ... by default, or `None` with `generate_names=False`.
@overload
def _check_feature_names_in(
    estimator: object, input_features: ToStr1D | None = None, *, generate_names: Literal[True] = True
) -> onp.Array1D[np.object_]: ...
@overload
def _check_feature_names_in(
    estimator: object, input_features: ToStr1D | None = None, *, generate_names: bool
) -> onp.Array1D[np.object_] | None: ...

#
def _generate_get_feature_names_out(
    estimator: object, n_features_out: Int, input_features: ToStr1D | None = None
) -> onp.Array1D[np.object_]: ...

# NOTE: The features are given by a mask, by their indices or by their names. This returns a mask, or `None` if there are none.
def _check_categorical_features(
    X: object,
    categorical_features: Literal["from_dtype"]
    | Sequence[bool | int | str]
    | onp.CanArrayND[np.bool | npc.signedinteger | np.str_ | np.object_]
    | None,
) -> onp.Array1D[np.bool] | None: ...

# NOTE: A mapping that is not a `dict` is not accepted, although it is not reported here: a `dict[str, Int]` would reject a
# `dict[str, int]` that is kept in a variable.
def _check_monotonic_cst(
    estimator: object, monotonic_cst: onp.ToInt1D | Mapping[str, Int] | None = None
) -> onp.Array1D[np.int8]: ...

# NOTE: For `None`, this returns 1, or `True` if the labels are booleans.
@overload
def _check_pos_label_consistency(pos_label: None, y_true: ToLabel1D) -> int: ...
@overload
def _check_pos_label_consistency[LabelT: Label](pos_label: LabelT, y_true: ToLabel1D) -> LabelT: ...

#
def _to_object_array(sequence: Sequence[object] | onp.CanArrayND[Any]) -> onp.Array1D[np.object_]: ...
def _check_feature_names(estimator: object, X: object, *, reset: bool) -> None: ...
def _check_n_features(estimator: object, X: object, reset: bool) -> None: ...

# NOTE: This validates `X`, `y` or both. The overloads are those of `check_array` for `X`, those of `_check_y` for `y`, and those
# of `check_X_y` for both. With `skip_check_array=True`, the data are returned as they are.
# NOTE: Without a `y`, only `X` is returned. `y=None` does the same if it is passed by keyword: by position, it would match two
# overloads for an argument without a type, and `X, y = validate_data(self, X, y)` would then always return `Any`.
# NOTE: The `**check_params` are not used with `validate_separately`: its two `dict`s are the options for `X` and for `y`.
@overload  # `X`: an array, the dtype is known
def validate_data[ScalarT: np.generic](  # type: ignore[overload-overlap]
    _estimator: object,
    /,
    X: object,
    *,
    y: Literal["no_validation"] | None = "no_validation",
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: Literal[False] = False,
    accept_sparse: Literal[False] = False,
    dtype: _ToDType[ScalarT],
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    **check_params: Unpack[_CheckArrayOptions],
) -> onp.Array2D[ScalarT]: ...
@overload  # `X`: an array (default)
def validate_data(  # type: ignore[overload-overlap]
    _estimator: object,
    /,
    X: object,
    *,
    y: Literal["no_validation"] | None = "no_validation",
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: Literal[False] = False,
    accept_sparse: Literal[False] = False,
    dtype: _ToDTypes = "numeric",
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    **check_params: Unpack[_CheckArrayOptions],
) -> onp.Array2D[Any]: ...
@overload  # `X`: an array or CSR
def validate_data(  # type: ignore[overload-overlap]
    _estimator: object,
    /,
    X: object,
    *,
    y: Literal["no_validation"] | None = "no_validation",
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: Literal[False] = False,
    accept_sparse: Literal["csr"],
    dtype: _ToDTypes = "numeric",
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    **check_params: Unpack[_CheckArrayOptions],
) -> onp.Array2D[Any] | _CSR: ...
@overload  # `X`: an array or CSC
def validate_data(  # type: ignore[overload-overlap]
    _estimator: object,
    /,
    X: object,
    *,
    y: Literal["no_validation"] | None = "no_validation",
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: Literal[False] = False,
    accept_sparse: Literal["csc"],
    dtype: _ToDTypes = "numeric",
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    **check_params: Unpack[_CheckArrayOptions],
) -> onp.Array2D[Any] | _CSC: ...
@overload  # `X`: an array, CSR or CSC
def validate_data(  # type: ignore[overload-overlap]
    _estimator: object,
    /,
    X: object,
    *,
    y: Literal["no_validation"] | None = "no_validation",
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: Literal[False] = False,
    accept_sparse: _ToCompressed,
    dtype: _ToDTypes = "numeric",
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    **check_params: Unpack[_CheckArrayOptions],
) -> onp.Array2D[Any] | _CSR | _CSC: ...
@overload  # `X`: as it is
def validate_data[XT](  # type: ignore[overload-overlap]
    _estimator: object,
    /,
    X: XT,
    *,
    y: Literal["no_validation"] | None = "no_validation",
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: Literal[True],
    **check_params: Any,
) -> XT: ...
@overload  # `X`: anything else
def validate_data(  # type: ignore[overload-overlap]
    _estimator: object,
    /,
    X: object,
    *,
    y: Literal["no_validation"] | None = "no_validation",
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: bool = False,
    accept_sparse: _ToFormats = False,
    dtype: _ToDTypes = "numeric",
    ensure_2d: bool = True,
    allow_nd: bool = False,
    **check_params: Unpack[_CheckArrayOptions],
) -> onp.ArrayND[Any] | Any: ...
@overload  # `y`: one output (default)
def validate_data(
    _estimator: object,
    /,
    X: Literal["no_validation"] = "no_validation",
    *,
    y: object,
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: Literal[False] = False,
    multi_output: Literal[False] = False,
    y_numeric: bool = False,
    estimator: object = None,
) -> onp.Array1D[Any]: ...
@overload  # `y`: anything else
def validate_data(
    _estimator: object,
    /,
    X: Literal["no_validation"] = "no_validation",
    *,
    y: object,
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: bool = False,
    multi_output: bool = False,
    y_numeric: bool = False,
    estimator: object = None,
) -> onp.ArrayND[Any] | Any: ...
@overload  # `X` and `y`: an array, the dtype is known
def validate_data[ScalarT: np.generic](
    _estimator: object,
    /,
    X: object,
    y: object,
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: Literal[False] = False,
    *,
    accept_sparse: Literal[False] = False,
    dtype: _ToDType[ScalarT],
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    multi_output: Literal[False] = False,
    **check_params: Unpack[_CheckXyOptions],
) -> tuple[onp.Array2D[ScalarT], onp.Array1D[Any]]: ...
@overload  # `X` and `y`: an array (default)
def validate_data(
    _estimator: object,
    /,
    X: object,
    y: object,
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: Literal[False] = False,
    *,
    accept_sparse: Literal[False] = False,
    dtype: _ToDTypes = "numeric",
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    multi_output: Literal[False] = False,
    **check_params: Unpack[_CheckXyOptions],
) -> tuple[onp.Array2D[Any], onp.Array1D[Any]]: ...
@overload  # `X` and `y`: an array, several outputs
def validate_data(
    _estimator: object,
    /,
    X: object,
    y: object,
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: Literal[False] = False,
    *,
    accept_sparse: Literal[False] = False,
    dtype: _ToDTypes = "numeric",
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    multi_output: bool,
    **check_params: Unpack[_CheckXyOptions],
) -> tuple[onp.Array2D[Any], onp.ArrayND[Any] | Any]: ...
@overload  # `X` and `y`: an array or CSR
def validate_data(
    _estimator: object,
    /,
    X: object,
    y: object,
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: Literal[False] = False,
    *,
    accept_sparse: Literal["csr"],
    dtype: _ToDTypes = "numeric",
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    multi_output: Literal[False] = False,
    **check_params: Unpack[_CheckXyOptions],
) -> tuple[onp.Array2D[Any] | _CSR, onp.Array1D[Any]]: ...
@overload  # `X` and `y`: an array or CSC
def validate_data(
    _estimator: object,
    /,
    X: object,
    y: object,
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: Literal[False] = False,
    *,
    accept_sparse: Literal["csc"],
    dtype: _ToDTypes = "numeric",
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    multi_output: Literal[False] = False,
    **check_params: Unpack[_CheckXyOptions],
) -> tuple[onp.Array2D[Any] | _CSC, onp.Array1D[Any]]: ...
@overload  # `X` and `y`: an array, CSR or CSC
def validate_data(
    _estimator: object,
    /,
    X: object,
    y: object,
    reset: bool = True,
    validate_separately: Literal[False] = False,
    skip_check_array: Literal[False] = False,
    *,
    accept_sparse: _ToCompressed,
    dtype: _ToDTypes = "numeric",
    ensure_2d: Literal[True] = True,
    allow_nd: Literal[False] = False,
    multi_output: Literal[False] = False,
    **check_params: Unpack[_CheckXyOptions],
) -> tuple[onp.Array2D[Any] | _CSR | _CSC, onp.Array1D[Any]]: ...
@overload  # `X` and `y`: as they are
def validate_data[XT, YT](
    _estimator: object,
    /,
    X: XT,
    y: YT,
    reset: bool = True,
    validate_separately: Literal[False] | tuple[dict[str, Any], dict[str, Any]] = False,
    *,
    skip_check_array: Literal[True],
    **check_params: Any,
) -> tuple[XT, YT]: ...
@overload  # `X` and `y`: anything else
def validate_data(
    _estimator: object,
    /,
    X: object,
    y: object,
    reset: bool = True,
    validate_separately: Literal[False] | tuple[dict[str, Any], dict[str, Any]] = False,
    skip_check_array: bool = False,
    *,
    accept_sparse: _ToFormats = False,
    dtype: _ToDTypes = "numeric",
    ensure_2d: bool = True,
    allow_nd: bool = False,
    multi_output: bool = False,
    **check_params: Unpack[_CheckXyOptions],
) -> tuple[onp.ArrayND[Any] | Any, onp.ArrayND[Any] | Any]: ...
