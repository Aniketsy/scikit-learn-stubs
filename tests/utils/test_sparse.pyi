from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

from sklearn.utils import _align_api_if_sparse

X: onp.Array2D[np.float64]
rows: list[list[float]]
X_csr_matrix: sp.csr_matrix[np.float64]
X_csr_array: sp.csr_array[np.bool]
X_csc_matrix: sp.csc_matrix[np.int64]
X_csc_array: sp.csc_array[np.float64]
X_coo: sp.coo_array[np.float64]
X_lil: sp.lil_matrix[np.float64]

###
# Sparse data become a matrix or an array, as the `sparse_interface` option says,

assert_type(_align_api_if_sparse(X_csr_matrix), sp.csr_matrix[np.float64] | sp.csr_array[np.float64])
assert_type(_align_api_if_sparse(X=X_csr_array), sp.csr_matrix[np.bool] | sp.csr_array[np.bool])
assert_type(_align_api_if_sparse(X_csc_matrix), sp.csc_matrix[np.int64] | sp.csc_array[np.int64])
assert_type(_align_api_if_sparse(X=X_csc_array), sp.csc_matrix[np.float64] | sp.csc_array[np.float64])
assert_type(_align_api_if_sparse(X_csr_matrix).shape, tuple[int, int])
assert_type(_align_api_if_sparse(X_coo), Any)
assert_type(_align_api_if_sparse(X=X_lil), Any)

# and everything else is returned as it is
assert_type(_align_api_if_sparse(X), onp.Array2D[np.float64])
assert_type(_align_api_if_sparse(X=rows), list[list[float]])
assert_type(_align_api_if_sparse(None), None)

_align_api_if_sparse()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
