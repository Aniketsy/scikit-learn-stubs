from typing import assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn.utils import safe_mask
from sklearn.utils._mask import _get_dense_mask, _get_mask, axis0_safe_slice, indices_to_mask

# a dataframe, e.g. of pandas: only its length is used here
class _DataFrame:
    def __len__(self, /) -> int: ...

X: onp.Array2D[np.float64]
X_f32: onp.Array2D[np.float32]
X_str: onp.Array2D[np.str_]
labels: onp.Array1D[np.str_]
rows: list[list[float]]
df: _DataFrame

X_csr_matrix: sp.csr_matrix[np.float32]
X_csr_array: sp.csr_array[np.float64]
X_csc_matrix: sp.csc_matrix[np.int64]
X_csc_array: sp.csc_array[np.float64]
X_coo: sp.coo_array[np.float64]

mask: onp.Array1D[np.bool]
indices: onp.Array1D[np.int64]
np_int: np.int64

###
# `safe_mask` returns the mask, or the indices of its rows if the data are sparse.

assert_type(safe_mask(X, mask), onp.Array1D[np.bool | npc.integer])
assert_type(safe_mask(X=X_csr_array, mask=[True, False, True]), onp.Array1D[np.bool | npc.integer])
assert_type(safe_mask(X_csc_matrix, mask), onp.Array1D[np.bool | npc.integer])
assert_type(safe_mask(rows, indices), onp.Array1D[np.bool | npc.integer])
assert_type(safe_mask(df, (0, 2)), onp.Array1D[np.bool | npc.integer])

safe_mask(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
safe_mask(None, mask)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
safe_mask(X, "all")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
safe_mask(X, [0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
safe_mask(X_csr_array, X_csr_array)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(indices_to_mask(indices, 5), onp.Array1D[np.bool])
assert_type(indices_to_mask(indices=[0, 2], mask_length=np_int), onp.Array1D[np.bool])

indices_to_mask(indices)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
indices_to_mask(2, 5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
indices_to_mask([0.5, 1.5], 5)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
indices_to_mask([0, 2], 5.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# `axis0_safe_slice` returns the rows themselves, which are an empty array of `float64` if there are none.

assert_type(axis0_safe_slice(X, mask, 3), onp.Array2D[np.float64])
assert_type(axis0_safe_slice(X_f32, mask, 0), onp.Array2D[np.float32 | np.float64])
assert_type(axis0_safe_slice(X_str, [0, 2], 2), onp.Array2D[np.str_ | np.float64])
assert_type(axis0_safe_slice(X=X_csr_matrix, mask=[0, 2], len_mask=np_int), sp.csr_matrix[np.float32] | onp.Array2D[np.float64])
assert_type(axis0_safe_slice(X_csc_array, mask, 3), sp.csc_array[np.float64] | onp.Array2D[np.float64])

axis0_safe_slice(X, mask)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
axis0_safe_slice(rows, mask, 3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
axis0_safe_slice(X, "all", 3)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
axis0_safe_slice(X, mask, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The masks of the values that are equal to a given one: a dense mask for dense data, and a sparse mask for sparse data.

assert_type(_get_dense_mask(X, np.nan), onp.Array2D[np.bool])
assert_type(_get_dense_mask(X=labels, value_to_mask="spam"), onp.Array1D[np.bool])

_get_dense_mask(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_get_dense_mask(rows, np.nan)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_get_dense_mask(X_csr_array, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_get_mask(X_f32, -1), onp.Array2D[np.bool])
assert_type(_get_mask(X=labels, value_to_mask="spam"), onp.Array1D[np.bool])
assert_type(_get_mask(X_csr_matrix, np.nan), sp.csr_matrix[np.bool] | sp.csr_array[np.bool])
assert_type(_get_mask(X=X_csr_array, value_to_mask=-1), sp.csr_matrix[np.bool] | sp.csr_array[np.bool])
assert_type(_get_mask(X_csc_matrix, -1), sp.csc_matrix[np.bool] | sp.csc_array[np.bool])
assert_type(_get_mask(X=X_csc_array, value_to_mask=np.nan), sp.csc_matrix[np.bool] | sp.csc_array[np.bool])

_get_mask(X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_get_mask(rows, np.nan)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# only these two formats are supported
_get_mask(X_coo, np.nan)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
