from collections.abc import Callable, Iterable, Sequence
from typing import Any, Literal, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from sklearn._typing import Bool, Float, Int, Sparse, ToFloat1D2D, ToRandomState

# The dtype of the results: `float64`, or `float32` for `float32` data
type _Floating = np.float32 | np.float64
# How the power iterations are normalized
type _Normalizer = Literal["auto", "QR", "LU", "none"]
# The sparse data that `safe_sqr` returns in the same format
type _ToSquare = (
    sp.csr_matrix[Any] | sp.csr_array[Any] | sp.csc_matrix[Any] | sp.csc_array[Any] | sp.coo_matrix[Any] | sp.coo_array[Any]
)
# An array-like with one dimension, which can hold values of any type
type _ToValues = Sequence[object] | onp.CanArrayND[Any]

# NOTE: The result is an array without dimensions, which is used like a number. It is annotated as a scalar, because the
# type-checkers would take the result of a calculation with that array, e.g. of `0.5 * squared_norm(w)`, for an array as well.
def squared_norm[ScalarT: npc.number](x: onp.ArrayND[ScalarT]) -> ScalarT: ...

# NOTE: The squares are integers if the data are.
@overload  # the norms (default)
def row_norms(X: onp.ToFloat2D | Sparse, squared: Literal[False] = False) -> onp.Array1D[_Floating]: ...
@overload  # their squares
def row_norms(X: onp.ToFloat2D | Sparse, squared: Bool) -> onp.Array1D[_Floating | npc.integer]: ...

#
def fast_logdet(A: onp.ToFloat2D) -> float: ...
def density(w: onp.ArrayND[Any] | Sparse | None) -> float: ...

# NOTE: The result is only sparse if both `a` and `b` are sparse. It has the CSR format then, or the CSC format if `a` has it.
# NOTE: For two arrays with one dimension, the result is a number, which is left to the `Any`.
@overload  # `a` is dense
def safe_sparse_dot(
    a: onp.ArrayND[Any], b: onp.ArrayND[Any] | Sparse, *, dense_output: Bool = False
) -> onp.ArrayND[Any] | Any: ...
@overload  # `b` is dense
def safe_sparse_dot(a: Sparse, b: onp.ArrayND[Any], *, dense_output: Bool = False) -> onp.ArrayND[Any] | Any: ...
@overload  # sparse
def safe_sparse_dot(a: Sparse, b: Sparse, *, dense_output: Literal[False] = False) -> Any: ...
@overload  # dense or sparse, as `dense_output` says
def safe_sparse_dot(a: Sparse, b: Sparse, *, dense_output: Bool) -> onp.ArrayND[Any] | Any: ...

# NOTE: The private `_randomized_range_finder` and `_randomized_svd` also accept a `LinearOperator`, which `PCA` uses for sparse
# data. The two public functions do not.
def randomized_range_finder(
    A: onp.ToFloat2D | Sparse,
    *,
    size: Int,
    n_iter: Int,
    power_iteration_normalizer: _Normalizer = "auto",
    random_state: ToRandomState | None = None,
) -> onp.Array2D[_Floating]: ...
def _randomized_range_finder(
    A: onp.ArrayND[Any] | Sparse | LinearOperator[Any],
    *,
    size: Int,
    n_iter: Int,
    power_iteration_normalizer: _Normalizer = "auto",
    random_state: ToRandomState | None = None,
) -> onp.Array2D[Any]: ...
def randomized_svd(
    M: onp.ToFloat2D | Sparse,
    n_components: Int,
    *,
    n_oversamples: Int = 10,
    n_iter: Int | Literal["auto"] = "auto",
    power_iteration_normalizer: _Normalizer = "auto",
    transpose: Bool | Literal["auto"] = "auto",
    flip_sign: Bool = True,
    random_state: ToRandomState | None = None,
    svd_lapack_driver: Literal["gesdd", "gesvd"] = "gesdd",
) -> tuple[onp.Array2D[_Floating], onp.Array1D[_Floating], onp.Array2D[_Floating]]: ...
def _randomized_svd(
    M: onp.ArrayND[Any] | Sparse | LinearOperator[Any],
    n_components: Int,
    *,
    n_oversamples: Int = 10,
    n_iter: Int | Literal["auto"] = "auto",
    power_iteration_normalizer: _Normalizer = "auto",
    transpose: Bool | Literal["auto"] = "auto",
    flip_sign: Bool = True,
    random_state: ToRandomState | None = None,
    svd_lapack_driver: Literal["gesdd", "gesvd"] = "gesdd",
) -> tuple[onp.Array2D[Any], onp.Array1D[Any], onp.Array2D[Any]]: ...

# NOTE: "value" is documented as another `selection`, but it raises a `NotImplementedError`.
def _randomized_eigsh(
    M: onp.ArrayND[Any] | Sparse,
    n_components: Int,
    *,
    n_oversamples: Int = 10,
    n_iter: Int | Literal["auto"] = "auto",
    power_iteration_normalizer: _Normalizer = "auto",
    selection: Literal["module"] = "module",
    random_state: ToRandomState | None = None,
) -> tuple[onp.Array1D[Any], onp.Array2D[Any]]: ...

#
def weighted_mode(
    a: onp.ToFloatND, w: onp.ToFloat | onp.ToFloatND, *, axis: Int | None = 0
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...

# NOTE: This writes the result to `out`, if it is given, and returns that array.
@overload
def cartesian(arrays: Iterable[_ToValues], out: None = None) -> onp.Array2D[Any]: ...
@overload
def cartesian[OutT: onp.ArrayND[Any]](arrays: Iterable[_ToValues], out: OutT) -> OutT: ...

# NOTE: This changes the signs in both of the arrays, and returns the same arrays. One of them can be `None`, but not the one that
# the decision is based on.
@overload  # based on `u` (default)
def svd_flip[UT: onp.ArrayND[Any], VT: onp.ArrayND[Any] | None](
    u: UT, v: VT, u_based_decision: Literal[True] = True
) -> tuple[UT, VT]: ...
@overload  # based on either
def svd_flip[UT: onp.ArrayND[Any], VT: onp.ArrayND[Any]](u: UT, v: VT, u_based_decision: Bool = True) -> tuple[UT, VT]: ...
@overload  # based on `v`
def svd_flip[UT: onp.ArrayND[Any] | None, VT: onp.ArrayND[Any]](
    u: UT, v: VT, u_based_decision: Literal[False]
) -> tuple[UT, VT]: ...

# NOTE: An array of integers raises an exception.
@overload  # an array
def softmax[ScalarT: npc.floating](X: onp.CanArrayND[ScalarT], copy: Bool = True) -> onp.Array2D[ScalarT]: ...
@overload  # a list of rows
def softmax(X: Sequence[onp.ToFloat1D], copy: Bool = True) -> onp.Array2D[np.float64]: ...

#
def make_nonnegative[DataT: onp.ArrayND[Any] | Sparse](X: DataT, min_value: Float = 0) -> DataT: ...

# NOTE: This returns what `op` returns, e.g. a number for `np.sum`, or an array if it is called with an `axis`.
def _safe_accumulator_op(op: Callable[..., object], x: onp.ArrayND[Any], *args: Any, **kwargs: Any) -> Any: ...

# NOTE: The variance is only computed if there is a `last_variance`.
@overload
def _incremental_mean_and_var(
    X: onp.ArrayND[Any],
    last_mean: onp.ToFloat | onp.ToFloat1D,
    last_variance: None,
    last_sample_count: onp.ToFloat | onp.ArrayND[Any],
    sample_weight: onp.ArrayND[Any] | None = None,
) -> tuple[onp.Array1D[np.float64], None, onp.Array1D[np.float64]]: ...
@overload
def _incremental_mean_and_var(
    X: onp.ArrayND[Any],
    last_mean: onp.ToFloat | onp.ToFloat1D,
    last_variance: onp.ToFloat | onp.ToFloat1D,
    last_sample_count: onp.ToFloat | onp.ArrayND[Any],
    sample_weight: onp.ArrayND[Any] | None = None,
) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...

#
def _deterministic_vector_sign_flip[ArrayT: onp.Array2D[Any]](u: ArrayT) -> ArrayT: ...

# NOTE: With `weights`, the result is an array without dimensions, like that of `squared_norm`.
def _nanaverage(a: onp.ArrayND[Any], weights: onp.ToFloatND | None = None) -> float: ...

# NOTE: Sparse data keep their format if it is CSR, CSC or COO, and get the CSR format otherwise.
@overload  # CSR, CSC or COO
def safe_sqr[SparseT: _ToSquare](X: SparseT, *, copy: Bool = True) -> SparseT: ...
@overload  # any other format
def safe_sqr(X: Sparse, *, copy: Bool = True) -> Any: ...
@overload  # an array of numbers
def safe_sqr[ScalarT: npc.number, ShapeT: tuple[int, ...]](
    X: onp.ArrayND[ScalarT, ShapeT], *, copy: Bool = True
) -> onp.ArrayND[ScalarT, ShapeT]: ...
@overload  # any other array-like
def safe_sqr(X: ToFloat1D2D, *, copy: Bool = True) -> onp.ArrayND[Any]: ...

#
def _approximate_mode(
    class_counts: onp.ArrayND[npc.integer], n_draws: Int, rng: ToRandomState | None
) -> onp.Array1D[np.int64]: ...
