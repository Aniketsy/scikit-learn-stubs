from _typeshed import Incomplete
from typing import Any, Literal, overload

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

from sklearn._typing import Bool

# The dtype of the results: `float64`, or `float32` for `float32` data
type _Floating = np.float32 | np.float64
# Sparse data with two dimensions. A `csr_array` with one dimension makes Python crash in `mean_variance_axis`.
type _Sparse2D = sp.spmatrix | sp.sparray[Any, tuple[int, int]]

# NOTE: Only the CSR and CSC formats work, any other one raises a `TypeError`. All of them are accepted here, because the
# type-checkers don't know the format after `if issparse(X):`.
@overload  # the means and the variances (default)
def mean_variance_axis(
    X: _Sparse2D, axis: Literal[0, 1], weights: onp.Array1D[_Floating] | None = None, return_sum_weights: Literal[False] = False
) -> tuple[onp.Array1D[_Floating], onp.Array1D[_Floating]]: ...
@overload  # also the sums of the weights (positional)
def mean_variance_axis(
    X: _Sparse2D, axis: Literal[0, 1], weights: onp.Array1D[_Floating] | None, return_sum_weights: Literal[True]
) -> tuple[onp.Array1D[_Floating], onp.Array1D[_Floating], onp.Array1D[_Floating]]: ...
@overload  # also the sums of the weights (keyword)
def mean_variance_axis(
    X: _Sparse2D, axis: Literal[0, 1], weights: onp.Array1D[_Floating] | None = None, *, return_sum_weights: Literal[True]
) -> tuple[onp.Array1D[_Floating], onp.Array1D[_Floating], onp.Array1D[_Floating]]: ...
@overload  # either of the two
def mean_variance_axis(
    X: _Sparse2D, axis: Literal[0, 1], weights: onp.Array1D[_Floating] | None = None, return_sum_weights: Bool = False
) -> (
    tuple[onp.Array1D[_Floating], onp.Array1D[_Floating]]
    | tuple[onp.Array1D[_Floating], onp.Array1D[_Floating], onp.Array1D[_Floating]]
): ...

# Marks this stub as incomplete, so that the names that aren't stubbed yet (e.g. `min_max_axis`) resolve to `Any`.
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
