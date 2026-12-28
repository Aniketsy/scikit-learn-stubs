from typing import Any, Literal, assert_type, type_check_only
from typing_extensions import TypedDict

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

from sklearn._typing import Bool, Int, ToRandomState
from sklearn.utils import _safe_indexing, resample, shuffle
from sklearn.utils._indexing import (
    _array_indexing,
    _determine_key_type,
    _get_column_indices,
    _get_column_indices_for_bool_or_int,
    _list_indexing,
    _narwhals_indexing,
    _pandas_indexing,
    _safe_assign,
)

# a dataframe, e.g. of pandas: only its length is used here
class _DataFrame:
    def __len__(self, /) -> int: ...

# the options of `shuffle` and of `resample`, all of them at once
@type_check_only
class _ShuffleOptions(TypedDict, closed=True):
    random_state: ToRandomState | None
    n_samples: Int | None

@type_check_only
class _ResampleOptions(TypedDict, closed=True):
    replace: Bool
    n_samples: Int | None
    random_state: ToRandomState | None
    stratify: list[int] | list[list[str]] | onp.Array1D[np.int64] | onp.Array2D[np.object_] | None
    sample_weight: list[float] | onp.Array1D[np.float64] | onp.Array1D[np.int64] | None

shuffle_options: _ShuffleOptions
resample_options: _ResampleOptions

X: onp.Array2D[np.float64]
X_3d: onp.Array3D[np.float32]
y: onp.Array1D[np.int64]
rows: list[list[float]]
names: list[str]
names_tuple: tuple[str, ...]
df: _DataFrame
X_any: Any

X_csr: sp.csr_array[np.float64]
X_csc: sp.csc_matrix[np.bool]
X_lil: sp.lil_array[np.int64]
X_csr_1d: sp.csr_array[np.float64, tuple[int]]

# several rows or columns: their indices, a mask, or the names of the columns
indices: onp.Array1D[np.int64]
mask: onp.Array1D[np.bool]
columns: onp.Array1D[np.object_]
np_int: np.int64
flag: Bool
rng: np.random.RandomState
# everything that these parameters accept
type _AnyData = (
    list[str]
    | onp.Array2D[np.float64]
    | onp.Array2D[np.int64]
    | _DataFrame
    | sp.csr_matrix[np.float64]
    | sp.csc_array[np.float64]
)
any_data: _AnyData
any_array: onp.Array2D[np.float64] | onp.Array2D[np.int64] | sp.csr_matrix[np.float64] | sp.csc_array[np.float64]
any_axis: Literal[0, 1]
any_key_type: Literal["int", "str", "bool"] | None
any_indices: Int | slice | list[int] | tuple[bool, ...] | onp.Array1D[np.int64] | onp.Array1D[np.bool]
any_key: Int | str | slice | list[int] | onp.Array1D[np.bool] | list[str] | onp.Array1D[np.object_]

###
# `_safe_indexing` selects rows by default. Several of them are the same kind of data as `X`,

assert_type(_safe_indexing(X, indices), onp.Array2D[np.float64])
assert_type(_safe_indexing(X, mask), onp.Array2D[np.float64])
assert_type(_safe_indexing(X=X, indices=[0, 2], axis=0), onp.Array2D[np.float64])
assert_type(_safe_indexing(X_3d, (True, False, True)), onp.Array3D[np.float32])
assert_type(_safe_indexing(y, indices, axis=0), onp.Array1D[np.int64])
assert_type(_safe_indexing(X, slice(0, 2)), onp.Array2D[np.float64])
assert_type(_safe_indexing(X, None), onp.Array2D[np.float64])
assert_type(_safe_indexing(any_data, slice(0, 2), axis=any_axis), _AnyData)
assert_type(_safe_indexing(X_csr, indices), sp.csr_array[np.float64])
assert_type(_safe_indexing(X_csc, mask, axis=0), sp.csc_matrix[np.bool])
assert_type(_safe_indexing(X=X_lil, indices=slice(0, 2), axis=0), sp.lil_array[np.int64])
assert_type(_safe_indexing(df, [0, 2]), _DataFrame)
assert_type(_safe_indexing(df, mask), _DataFrame)
assert_type(_safe_indexing(df, slice(0, 2)), _DataFrame)
# and several items of a list or of a tuple are a list, unless they are a slice
assert_type(_safe_indexing(names, [0, 2]), list[str])
assert_type(_safe_indexing(rows, mask), list[list[float]])
assert_type(_safe_indexing(X=names_tuple, indices=indices, axis=0), list[str])
assert_type(_safe_indexing(range(10), (0, 2)), list[int])
assert_type(_safe_indexing(names, slice(0, 2)), list[str])
assert_type(_safe_indexing(names_tuple, slice(0, 2)), tuple[str, ...])

# One index gives an item of a list, or a row of any other data, whose type is not known.
assert_type(_safe_indexing(names, 0), str)
assert_type(_safe_indexing(names_tuple, 0), str)
assert_type(_safe_indexing(X=rows, indices=np_int, axis=0), list[float])
assert_type(_safe_indexing(X, 0), Any)
assert_type(_safe_indexing(y, np_int), Any)
assert_type(_safe_indexing(X_csr, 0), Any)
assert_type(_safe_indexing(df, 0, axis=0), Any)

# With `axis=1` it selects columns in the same way,
assert_type(_safe_indexing(X, indices, axis=1), onp.Array2D[np.float64])
assert_type(_safe_indexing(X, slice(0, 2), axis=1), onp.Array2D[np.float64])
assert_type(_safe_indexing(X_csr, mask, axis=1), sp.csr_array[np.float64])
assert_type(_safe_indexing(X=df, indices=[0, 2], axis=1), _DataFrame)
assert_type(_safe_indexing(any_data, indices, axis=any_axis), _AnyData)
assert_type(_safe_indexing(X, 0, axis=1), Any)
assert_type(_safe_indexing(X=X_csc, indices=np_int, axis=1), Any)
assert_type(_safe_indexing(any_array, 0, axis=any_axis), Any)
# and those of a dataframe also by their names
assert_type(_safe_indexing(df, "a", axis=1), Any)
assert_type(_safe_indexing(X=df, indices="a", axis=1), Any)
assert_type(_safe_indexing(df, ["a", "b"], axis=1), _DataFrame)
assert_type(_safe_indexing(X=df, indices=columns, axis=1), _DataFrame)
assert_type(_safe_indexing(df, slice("a", "b"), axis=1), _DataFrame)

# without the type of the data, that of the result is not known either
assert_type(_safe_indexing(X_any, indices), Any)
assert_type(_safe_indexing(X_any, [0, 2]), Any)
assert_type(_safe_indexing(X_any, 0), Any)

_safe_indexing(X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(df, axis=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(0, 0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(0, indices)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(0, slice(0, 2))  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(0, "a", axis=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(0, ["a", "b"], axis=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(X, 0.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(X, [0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(df, [0.5, 1.5], axis=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# names need `axis=1`
_safe_indexing(df, "a")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(df, ["a", "b"])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# there are only two dimensions
_safe_indexing(X, 0, axis=2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(X, indices, axis=2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(X, slice(0, 2), axis=2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(names, 0, axis=2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(names, [0, 2], axis=2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(df, "a", axis=2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_safe_indexing(X, indices, 1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###
# `shuffle` returns the same kind of data as well. The options do not change that.

assert_type(shuffle(X), onp.Array2D[np.float64])
assert_type(shuffle(y, random_state=0), onp.Array1D[np.int64])
assert_type(shuffle(X_3d, random_state=rng, n_samples=2), onp.Array3D[np.float32])
assert_type(shuffle(X, **shuffle_options), onp.Array2D[np.float64])
assert_type(shuffle(df), _DataFrame)
# a list, a tuple or another sequence becomes a list,
assert_type(shuffle(names), list[str])
assert_type(shuffle(names_tuple), list[str])
assert_type(shuffle(range(10), **shuffle_options), list[int])
# and sparse data get the CSR format
assert_type(shuffle(X_csc), sp.csr_matrix[np.bool])
assert_type(shuffle(X_csc, **shuffle_options), sp.csr_matrix[np.bool])
assert_type(shuffle(X_lil), sp.csr_array[np.int64])
assert_type(shuffle(X_csr_1d, **shuffle_options), sp.csr_array[np.float64, tuple[int]])
assert_type(shuffle(X_any), Any)
# several of them are returned in a list, which does not tell them apart
assert_type(shuffle(X, y), list[Any])
assert_type(shuffle(any_data, any_data, any_data, X_any, random_state=0), list[Any])
assert_type(shuffle(names_tuple, X_csc, **shuffle_options), list[Any])

shuffle()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
shuffle(0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
shuffle(X, None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
shuffle(0, y)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
shuffle(X, y, 0)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
shuffle(X, random_state="0")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# scikit-learn does not accept the generators of numpy
shuffle(X, random_state=np.random.default_rng(0))  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
shuffle(X, n_samples=0.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
shuffle(X, replace=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# the options can only be passed by keyword, and the data only by position
shuffle(X, 0)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
shuffle(names, 0)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
shuffle(X_csc, 0)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
shuffle(X_lil, 0)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
shuffle(array=X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
shuffle(array=names_tuple)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
shuffle(array=X_csc)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
shuffle(array=X_lil)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
shuffle(array=X, array2=y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###
# So does `resample`, which can also select the same item several times.

assert_type(resample(X), onp.Array2D[np.float64])
assert_type(resample(y, replace=False, n_samples=2, random_state=0, stratify=y), onp.Array1D[np.int64])
assert_type(resample(X_3d, n_samples=np_int, random_state=rng, sample_weight=[0.5, 1, 2]), onp.Array3D[np.float32])
assert_type(resample(X, **resample_options), onp.Array2D[np.float64])
assert_type(resample(df), _DataFrame)
assert_type(resample(names), list[str])
assert_type(resample(names_tuple), list[str])
assert_type(resample(range(10), **resample_options), list[int])
assert_type(resample(X_csc), sp.csr_matrix[np.bool])
assert_type(resample(X_csc, **resample_options), sp.csr_matrix[np.bool])
assert_type(resample(X_lil), sp.csr_array[np.int64])
assert_type(resample(X_csr_1d, **resample_options), sp.csr_array[np.float64, tuple[int]])
assert_type(resample(X_any), Any)
assert_type(resample(X, y), list[Any])
assert_type(resample(any_data, any_data, any_data, X_any, random_state=0), list[Any])
assert_type(resample(names_tuple, X_csc, **resample_options), list[Any])

resample()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
resample(0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
resample(X, None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
resample(0, y)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
resample(X, y, False)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
resample(X, replace="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
resample(X, n_samples=0.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
resample(X, random_state="0")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
resample(X, stratify=0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# this is documented, but it always raises an exception
resample(X, stratify=X_csr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
resample(X, sample_weight="weight")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
resample(X, sample_weight=rows)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
resample(X, True)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
resample(names, True)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
resample(X_csc, True)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
resample(X_lil, True)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
resample(array=X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
resample(array=names_tuple)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
resample(array=X_csc)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
resample(array=X_lil)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
resample(array=X, array2=y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###
# the type of the indices or of the names

assert_type(_determine_key_type(any_key), Literal["int", "str", "bool"] | None)
assert_type(_determine_key_type(key=flag, accept_slice=flag), Literal["int", "str", "bool"] | None)
assert_type(_determine_key_type(None, False), Literal["int", "str", "bool"] | None)

_determine_key_type()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_determine_key_type(0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_determine_key_type([0.5, 1.5])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_determine_key_type([0, 2], "no")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the functions that `_safe_indexing` uses, each for another kind of data
assert_type(_array_indexing(any_array, any_indices, any_key_type, any_axis), Any)
assert_type(_array_indexing(array=X_csc, key=mask, key_dtype="bool", axis=1), Any)

_array_indexing(X, indices, "int")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_array_indexing(rows, indices, "int", 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_array_indexing(X, "a", "str", 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_array_indexing(X, indices, "integer", 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_array_indexing(X, indices, "int", 2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_narwhals_indexing(df, any_key, any_key_type, any_axis), Any)
assert_type(_narwhals_indexing(X=df, key=["a", "b"], key_dtype="str", axis=1), Any)

_narwhals_indexing(df, "a", "str")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_narwhals_indexing(0, "a", "str", 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_narwhals_indexing(df, 0.5, "int", 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_narwhals_indexing(df, "a", "string", 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_narwhals_indexing(df, "a", "str", 2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_pandas_indexing(df, any_key, any_key_type, any_axis), Any)
assert_type(_pandas_indexing(X=df, key=["a", "b"], key_dtype="str", axis=1), Any)

_pandas_indexing(df, "a", "str")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_pandas_indexing(0, "a", "str", 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pandas_indexing(df, 0.5, "int", 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pandas_indexing(df, "a", "string", 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pandas_indexing(df, "a", "str", 2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_list_indexing(names, 0, any_key_type), str)
assert_type(_list_indexing(X=names, key=np_int, key_dtype="int"), str)
assert_type(_list_indexing(names, [0, 2], any_key_type), list[str])
assert_type(_list_indexing(names, slice(0, 2), None), list[str])
assert_type(_list_indexing(X=names, key=mask, key_dtype="bool"), list[str])

_list_indexing(names, 0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_list_indexing(X, 0, "int")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_list_indexing(X, [0, 2], "int")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_list_indexing(names, "a", "str")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_list_indexing(names, 0, "integer")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_list_indexing(names, [0, 2], "integer")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

assert_type(_safe_assign(X, X), None)
assert_type(_safe_assign(any_data, 0, row_indexer=any_indices, column_indexer=any_indices), None)
assert_type(_safe_assign(X=X_csr, values=X_csr, row_indexer=None, column_indexer=None), None)
assert_type(_safe_assign(df, 0, column_indexer=[0, 2]), None)

_safe_assign(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_safe_assign(0, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_safe_assign(X, 0, row_indexer=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_safe_assign(X, 0, column_indexer="a")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_safe_assign(X, 0, indices)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

# the indices of the columns that such a key selects
assert_type(_get_column_indices(any_data, any_key), list[int])
assert_type(_get_column_indices(X=X_csr, key=[0, 2]), list[int])

_get_column_indices(df)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_get_column_indices(0, "a")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_get_column_indices(df, 0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_get_column_indices_for_bool_or_int(any_indices, 3), list[int])
assert_type(_get_column_indices_for_bool_or_int(key=[True, False], n_columns=np_int), list[int])

_get_column_indices_for_bool_or_int(indices)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_get_column_indices_for_bool_or_int("a", 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_get_column_indices_for_bool_or_int(indices, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
