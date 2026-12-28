from typing import Any, overload

import numpy as np
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Sparse

# NOTE: Sparse data keep their format, and become a sparse matrix or a sparse array, as the `sparse_interface` option says.
# Everything else is returned as it is.
@overload  # CSR
def _align_api_if_sparse[ScalarT: npc.number | np.bool](
    X: sp.csr_matrix[ScalarT] | sp.csr_array[ScalarT],
) -> sp.csr_matrix[ScalarT] | sp.csr_array[ScalarT]: ...
@overload  # CSC
def _align_api_if_sparse[ScalarT: npc.number | np.bool](
    X: sp.csc_matrix[ScalarT] | sp.csc_array[ScalarT],
) -> sp.csc_matrix[ScalarT] | sp.csc_array[ScalarT]: ...
@overload  # any other format
def _align_api_if_sparse(X: Sparse) -> Any: ...
@overload  # dense
def _align_api_if_sparse[T](X: T) -> T: ...
