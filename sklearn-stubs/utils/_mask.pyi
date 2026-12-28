from collections.abc import Sized
from typing import Any, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Int, Sparse

# The rows that are selected: a mask of booleans, or the indices of the rows
type _ToMask = onp.ToInt1D

def _get_dense_mask[ShapeT: tuple[int, ...]](
    X: onp.ArrayND[Any, ShapeT], value_to_mask: object
) -> onp.ArrayND[np.bool, ShapeT]: ...

# NOTE: The mask of sparse data is sparse as well: a sparse matrix, or a sparse array with
# `sklearn.set_config(sparse_interface="sparray")`.
@overload  # dense
def _get_mask[ShapeT: tuple[int, ...]](X: onp.ArrayND[Any, ShapeT], value_to_mask: object) -> onp.ArrayND[np.bool, ShapeT]: ...
@overload  # CSR
def _get_mask(
    X: sp.csr_matrix[Any] | sp.csr_array[Any], value_to_mask: object
) -> sp.csr_matrix[np.bool] | sp.csr_array[np.bool]: ...
@overload  # CSC
def _get_mask(
    X: sp.csc_matrix[Any] | sp.csc_array[Any], value_to_mask: object
) -> sp.csc_matrix[np.bool] | sp.csc_array[np.bool]: ...

# NOTE: This returns the mask as an array. If `X` is sparse, a mask of booleans is converted to the indices of the rows.
def safe_mask(X: Sized | Sparse, mask: _ToMask) -> onp.Array1D[np.bool | npc.integer]: ...

# NOTE: This returns the selected rows, and not a mask as documented. If there are none, it returns an empty array of `float64`,
# also for sparse data.
@overload  # dense
def axis0_safe_slice[ScalarT: np.generic](
    X: onp.Array2D[ScalarT], mask: _ToMask, len_mask: Int
) -> onp.Array2D[ScalarT | np.float64]: ...
@overload  # sparse
def axis0_safe_slice[SparseT: Sparse](X: SparseT, mask: _ToMask, len_mask: Int) -> SparseT | onp.Array2D[np.float64]: ...

# NOTE: The indices are a list or an array: a tuple raises an `IndexError`.
def indices_to_mask(indices: onp.ToInt1D, mask_length: Int) -> onp.Array1D[np.bool]: ...
