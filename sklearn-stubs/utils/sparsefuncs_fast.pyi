from _typeshed import Incomplete

import numpy as np
import scipy.sparse as sp

# CSR data with two dimensions. They have to be floats, because integers can't be divided in place.
# NOTE: scikit-learn doesn't check the format: CSC data give wrong numbers without an error message, or can make Python crash.
type _CSR = sp.csr_matrix[np.float32 | np.float64] | sp.csr_array[np.float32 | np.float64]

def inplace_csr_row_normalize_l1(X: _CSR) -> None: ...
def inplace_csr_row_normalize_l2(X: _CSR) -> None: ...

# Marks this stub as incomplete, so that the names that aren't stubbed yet (e.g. `csr_row_norms`) resolve to `Any`.
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
