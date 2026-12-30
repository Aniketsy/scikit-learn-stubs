from _typeshed import Incomplete
from typing import Any, Literal, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Bool, Float, Int

# The dtype of the results: `float64`, or `float32` for `float32` data
type _Floating = np.float32 | np.float64
# Sparse data with two dimensions. A `csr_array` with one dimension can make Python crash in `mean_variance_axis`.
# NOTE: Only the CSR and CSC formats work, any other one raises a `TypeError`. All of them are accepted here, because the
# type-checkers don't know the format after `if issparse(X):`.
type _Sparse2D = sp.spmatrix | sp.sparray[Any, tuple[int, int]]
# The numbers that the columns or the rows are multiplied by
# NOTE: They are documented as an array of `float32` or `float64`, but the examples in the docstrings pass integers.
type _Scale = onp.Array1D[npc.floating | npc.integer]

# NOTE: scikit-learn doesn't check the format here, and CSC data give wrong numbers without an error message. So the stub only
# accepts CSR data.
def inplace_csr_column_scale(X: sp.csr_matrix[Any] | sp.csr_array[Any], scale: _Scale) -> None: ...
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

# NOTE: The results are `float32` or `float64`, like the data. Their dtype is `Any`, because they are usually put back into the
# variables that are passed as `last_mean`, `last_var` and `last_n`. With `float32 | float64`, mypy would report this.
def incr_mean_variance_axis(
    X: _Sparse2D,
    *,
    axis: Literal[0, 1],
    last_mean: onp.Array1D[npc.floating],
    last_var: onp.Array1D[npc.floating],
    last_n: Float | onp.Array1D[npc.floating | npc.integer],
    weights: onp.ToFloat1D | None = None,
) -> tuple[onp.Array1D[Any], onp.Array1D[Any], onp.Array1D[Any]]: ...
def inplace_column_scale(X: _Sparse2D, scale: _Scale) -> None: ...
def inplace_row_scale(X: _Sparse2D, scale: _Scale) -> None: ...
def inplace_swap_row(X: _Sparse2D, m: Int, n: Int) -> None: ...
def inplace_swap_column(X: _Sparse2D, m: Int, n: Int) -> None: ...

# Marks this stub as incomplete, so that the names that aren't stubbed yet (e.g. `min_max_axis`) resolve to `Any`.
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
