from collections.abc import Sequence, Sized
from typing import Any, Literal, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Bool, Int, Sparse, ToLabel1D2D, ToRandomState, ToStr1D

# The data to take samples from: a list, an array, a dataframe or sparse data
type _ToData = Sized | Sparse
# Several rows or columns: their indices, a mask of booleans, or the names of the columns of a dataframe
type _ToKeys = onp.ToInt1D | ToStr1D
# The type of the indices, or of the names
type _KeyType = Literal["int", "str", "bool"]

# NOTE: `_safe_indexing` uses these four, each for another kind of data. The `key_dtype` is what `_determine_key_type` returns.
def _array_indexing(
    array: onp.ArrayND[Any] | Sparse, key: Int | slice | onp.ToInt1D, key_dtype: _KeyType | None, axis: Literal[0, 1]
) -> Any: ...
def _narwhals_indexing(X: Sized, key: Int | str | slice | _ToKeys, key_dtype: _KeyType | None, axis: Literal[0, 1]) -> Any: ...
def _pandas_indexing(X: Sized, key: Int | str | slice | _ToKeys, key_dtype: _KeyType | None, axis: Literal[0, 1]) -> Any: ...
@overload
def _list_indexing[T](X: list[T], key: Int, key_dtype: _KeyType | None) -> T: ...
@overload
def _list_indexing[T](X: list[T], key: slice | onp.ToInt1D, key_dtype: _KeyType | None) -> list[T]: ...

#
def _determine_key_type(key: Int | Bool | str | slice | _ToKeys | None, accept_slice: Bool = True) -> _KeyType | None: ...

# NOTE: This function is documented, although its name is private. It returns the same kind of data as `X`. With a single index it
# returns an item of a list, or a row or a column of anything else, whose type is not described here.
# NOTE: The names of columns need `axis=1`, and `X` has to be a dataframe then.
# NOTE: The overload for arrays gives the same result as the one after it. It is there for data whose type is not known, for which
# basedpyright would otherwise answer with the only result that does not depend on the type of the data, which is a list.
@overload  # a slice, or all of the data
def _safe_indexing[DataT: _ToData](X: DataT, indices: slice | None, *, axis: Literal[0, 1] = 0) -> DataT: ...
@overload  # an item of a list
def _safe_indexing[T](X: Sequence[T], indices: Int, *, axis: Literal[0] = 0) -> T: ...
@overload  # a row or a column
def _safe_indexing(X: _ToData, indices: Int, *, axis: Literal[0, 1] = 0) -> Any: ...
@overload  # the name of a column
def _safe_indexing(X: Sized, indices: str, *, axis: Literal[1]) -> Any: ...
@overload  # several items of a list
def _safe_indexing[T](X: Sequence[T], indices: onp.ToInt1D, *, axis: Literal[0] = 0) -> list[T]: ...
@overload  # several rows of an array
def _safe_indexing[ScalarT: np.generic, ShapeT: tuple[int, ...]](
    X: onp.ArrayND[ScalarT, ShapeT], indices: onp.ToInt1D, *, axis: Literal[0] = 0
) -> onp.ArrayND[ScalarT, ShapeT]: ...
@overload  # several rows or columns
def _safe_indexing[DataT: _ToData](X: DataT, indices: onp.ToInt1D, *, axis: Literal[0, 1] = 0) -> DataT: ...
@overload  # the names of several columns
def _safe_indexing[DataT: Sized](X: DataT, indices: ToStr1D, *, axis: Literal[1]) -> DataT: ...

#
def _safe_assign(
    X: _ToData,
    values: object,
    *,
    row_indexer: Int | slice | onp.ToInt1D | None = None,
    column_indexer: Int | slice | onp.ToInt1D | None = None,
) -> None: ...
def _get_column_indices_for_bool_or_int(key: Int | slice | onp.ToInt1D, n_columns: Int) -> list[int]: ...
def _get_column_indices(X: _ToData, key: Int | str | slice | _ToKeys) -> list[int]: ...

# NOTE: For one argument, these return the same kind of data. Only a tuple or another sequence becomes a list, and sparse data get
# the CSR format. For several arguments, they return a list with such an item for each of them, which is `Any`: a list has only
# one type for all of its items.
# NOTE: `stratify` is documented to accept a sparse matrix, but that always raises a `TypeError`.
@overload  # a sparse matrix
def resample[ScalarT: npc.number | np.bool](
    array: sp.spmatrix[ScalarT],
    /,
    *,
    replace: Bool = True,
    n_samples: Int | None = None,
    random_state: ToRandomState | None = None,
    stratify: ToLabel1D2D | None = None,
    sample_weight: onp.ToFloat1D | None = None,
) -> sp.csr_matrix[ScalarT]: ...
@overload  # a sparse array
def resample[ScalarT: npc.number | np.bool, ShapeT: tuple[int] | tuple[int, int]](
    array: sp.sparray[ScalarT, ShapeT],
    /,
    *,
    replace: Bool = True,
    n_samples: Int | None = None,
    random_state: ToRandomState | None = None,
    stratify: ToLabel1D2D | None = None,
    sample_weight: onp.ToFloat1D | None = None,
) -> sp.csr_array[ScalarT, ShapeT]: ...
@overload  # a list, or another sequence
def resample[T](
    array: Sequence[T],
    /,
    *,
    replace: Bool = True,
    n_samples: Int | None = None,
    random_state: ToRandomState | None = None,
    stratify: ToLabel1D2D | None = None,
    sample_weight: onp.ToFloat1D | None = None,
) -> list[T]: ...
@overload  # an array, or a dataframe
def resample[DataT: Sized](
    array: DataT,
    /,
    *,
    replace: Bool = True,
    n_samples: Int | None = None,
    random_state: ToRandomState | None = None,
    stratify: ToLabel1D2D | None = None,
    sample_weight: onp.ToFloat1D | None = None,
) -> DataT: ...
@overload  # several
def resample(
    array: _ToData,
    array2: _ToData,
    /,
    *arrays: _ToData,
    replace: Bool = True,
    n_samples: Int | None = None,
    random_state: ToRandomState | None = None,
    stratify: ToLabel1D2D | None = None,
    sample_weight: onp.ToFloat1D | None = None,
) -> list[Any]: ...

#
@overload  # a sparse matrix
def shuffle[ScalarT: npc.number | np.bool](
    array: sp.spmatrix[ScalarT], /, *, random_state: ToRandomState | None = None, n_samples: Int | None = None
) -> sp.csr_matrix[ScalarT]: ...
@overload  # a sparse array
def shuffle[ScalarT: npc.number | np.bool, ShapeT: tuple[int] | tuple[int, int]](
    array: sp.sparray[ScalarT, ShapeT], /, *, random_state: ToRandomState | None = None, n_samples: Int | None = None
) -> sp.csr_array[ScalarT, ShapeT]: ...
@overload  # a list, or another sequence
def shuffle[T](array: Sequence[T], /, *, random_state: ToRandomState | None = None, n_samples: Int | None = None) -> list[T]: ...
@overload  # an array, or a dataframe
def shuffle[DataT: Sized](
    array: DataT, /, *, random_state: ToRandomState | None = None, n_samples: Int | None = None
) -> DataT: ...
@overload  # several
def shuffle(
    array: _ToData, array2: _ToData, /, *arrays: _ToData, random_state: ToRandomState | None = None, n_samples: Int | None = None
) -> list[Any]: ...
