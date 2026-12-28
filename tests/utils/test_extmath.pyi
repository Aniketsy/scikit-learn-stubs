from typing import Any, Literal, assert_type, type_check_only
from typing_extensions import TypedDict

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from sklearn._typing import Bool, Int, ToRandomState
from sklearn.utils import safe_sqr
from sklearn.utils.extmath import (
    _approximate_mode,
    _deterministic_vector_sign_flip,
    _incremental_mean_and_var,
    _nanaverage,
    _randomized_eigsh,
    _randomized_range_finder,
    _randomized_svd,
    _safe_accumulator_op,
    cartesian,
    density,
    fast_logdet,
    make_nonnegative,
    randomized_range_finder,
    randomized_svd,
    row_norms,
    safe_sparse_dot,
    softmax,
    squared_norm,
    svd_flip,
    weighted_mode,
)

# the result is `float32` or `float64`, like the data
type _Floating = np.float32 | np.float64
# a dense result, which is a number for two arrays with one dimension
type _Dense = onp.ArrayND[Any] | Any

# the options of the randomized functions, all of them at once
@type_check_only
class _RangeOptions(TypedDict, closed=True):
    size: Int
    n_iter: Int
    power_iteration_normalizer: Literal["auto", "QR", "LU", "none"]
    random_state: ToRandomState | None

@type_check_only
class _EighOptions(TypedDict, closed=True):
    n_oversamples: Int
    n_iter: Int | Literal["auto"]
    power_iteration_normalizer: Literal["auto", "QR", "LU", "none"]
    selection: Literal["module"]
    random_state: ToRandomState | None

@type_check_only
class _SVDOptions(TypedDict, closed=True):
    n_oversamples: Int
    n_iter: Int | Literal["auto"]
    power_iteration_normalizer: Literal["auto", "QR", "LU", "none"]
    transpose: Bool | Literal["auto"]
    flip_sign: Bool
    random_state: ToRandomState | None
    svd_lapack_driver: Literal["gesdd", "gesvd"]

# an array-like that is not a list, such as a series of pandas
class _Series:
    def __len__(self, /) -> int: ...
    def __array__(self, /) -> onp.Array1D[np.float64]: ...

range_options: _RangeOptions
eigh_options: _EighOptions
svd_options: _SVDOptions

X: onp.Array2D[np.float64]
X_f32: onp.Array2D[np.float32]
X_int: onp.Array2D[np.int64]
X_series: _Series
rows: list[list[float]]
y: onp.Array1D[np.int64]
weights: onp.Array1D[np.float64]
weights_f32: onp.Array1D[np.float32]
labels: onp.Array1D[np.str_]
# a square matrix
S: onp.Array2D[np.float64]

X_csr: sp.csr_array[np.float64]
X_csc: sp.csc_matrix[np.float32]
X_coo: sp.coo_array[np.int64]
X_lil: sp.lil_array[np.float64]
X_lil_matrix: sp.lil_matrix[np.float64]
X_csr_matrix: sp.csr_matrix[np.float64]
X_csc_array: sp.csc_array[np.float64]
X_coo_matrix: sp.coo_matrix[np.float64]
# a matrix that is only described by its products, e.g. from `scipy.sparse.linalg.aslinearoperator`
operator: LinearOperator[np.float64]

# the singular vectors of `X`
U: onp.Array2D[np.float64]
Vt: onp.Array2D[np.float64]
U_f32: onp.Array2D[np.float32]
Vt_f32: onp.Array2D[np.float32]
# the statistics of its columns
means: onp.Array1D[np.float64]
counts: onp.Array1D[np.int64]
# an array for the result of `cartesian`
out: onp.Array2D[np.int64]

flag: Bool
np_int: np.int64
np_float: np.float32
# everything that these parameters accept
any_array: onp.Array2D[np.float64] | onp.Array2D[np.int64]
any_sparse: sp.csr_matrix[np.float64] | sp.csc_array[np.float64]
any_data: onp.Array2D[np.float64] | onp.Array2D[np.int64] | sp.csr_matrix[np.float64] | sp.csc_array[np.float64]

###
# the norms

assert_type(squared_norm(X), np.float64)
assert_type(squared_norm(x=X_f32), np.float32)
assert_type(squared_norm(y), np.int64)

squared_norm()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
squared_norm(rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
squared_norm(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
squared_norm(labels)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]

assert_type(row_norms(X), onp.Array1D[_Floating])
assert_type(row_norms(X=rows, squared=False), onp.Array1D[_Floating])
assert_type(row_norms(any_data, False), onp.Array1D[_Floating])
# the squares are integers if the data are
assert_type(row_norms(X_int, True), onp.Array1D[_Floating | npc.integer])
assert_type(row_norms(X=any_data, squared=True), onp.Array1D[_Floating | npc.integer])
assert_type(row_norms(rows, squared=flag), onp.Array1D[_Floating | npc.integer])

row_norms()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
row_norms([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
row_norms([0.5, 1.5], squared=True)  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
row_norms(X, squared="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# the logarithm of the determinant, and the part of the values that are not zero

assert_type(fast_logdet(S), float)
assert_type(fast_logdet(A=[[2, 0.5], [0.5, 1]]), float)

fast_logdet()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
fast_logdet([2, 0.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
fast_logdet(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(density(X), float)
assert_type(density(w=any_data), float)
assert_type(density(None), float)

density()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
density([0, 0.5, 0])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The product is dense if one of the two is dense,

assert_type(safe_sparse_dot(X, S), _Dense)
assert_type(safe_sparse_dot(X, X_csr, dense_output=True), _Dense)
assert_type(safe_sparse_dot(a=any_array, b=any_data, dense_output=flag), _Dense)
assert_type(safe_sparse_dot(X_csr, S), _Dense)
assert_type(safe_sparse_dot(X_csc, S, dense_output=False), _Dense)
assert_type(safe_sparse_dot(a=any_sparse, b=any_array, dense_output=flag), _Dense)
# or with `dense_output`,
assert_type(safe_sparse_dot(X_csr, X_csc_array, dense_output=True), _Dense)
assert_type(safe_sparse_dot(a=any_sparse, b=any_sparse, dense_output=flag), _Dense)
assert_type(safe_sparse_dot(any_data, any_data, dense_output=True), _Dense)
# and sparse otherwise
assert_type(safe_sparse_dot(X_csr, X_csc_array), Any)
assert_type(safe_sparse_dot(a=any_sparse, b=any_sparse, dense_output=False), Any)

safe_sparse_dot(X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(X_csr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(rows, S)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(X, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(X_csr, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(None, X_csr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(X_csr, dense_output=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(X_csr, None, dense_output=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(None, X_csr, dense_output=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(X, S, dense_output="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(X_csr, S, dense_output="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(X_csr, X_csr, dense_output="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(X, S, True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(X_csr, S, True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
safe_sparse_dot(X_csr, X_csr, True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# a dense result has the methods of an array
safe_sparse_dot(X, S).toarray()  # type: ignore[union-attr]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# the randomized algorithms

assert_type(randomized_range_finder(X, size=2, n_iter=2), onp.Array2D[_Floating])
assert_type(randomized_range_finder(A=rows, **range_options), onp.Array2D[_Floating])
assert_type(randomized_range_finder(any_data, **range_options), onp.Array2D[_Floating])

randomized_range_finder(size=2, n_iter=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
randomized_range_finder(X, n_iter=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
randomized_range_finder(X, size=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
randomized_range_finder([0.5, 1.5], size=2, n_iter=2)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_range_finder(operator, size=2, n_iter=2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_range_finder(X, size=0.5, n_iter=2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# this has to be a number, unlike in `randomized_svd`
randomized_range_finder(X, size=2, n_iter="auto")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_range_finder(X, size=2, n_iter=2, power_iteration_normalizer="qr")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_range_finder(X, size=2, n_iter=2, random_state=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_range_finder(X, 2, n_iter=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]

assert_type(_randomized_range_finder(X, size=2, n_iter=2), onp.Array2D[Any])
assert_type(_randomized_range_finder(A=any_data, **range_options), onp.Array2D[Any])
assert_type(_randomized_range_finder(operator, size=2, n_iter=2), onp.Array2D[Any])

_randomized_range_finder(size=2, n_iter=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_randomized_range_finder(X, n_iter=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_randomized_range_finder(X, size=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_randomized_range_finder(rows, size=2, n_iter=2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_range_finder(X, size=0.5, n_iter=2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_range_finder(X, size=2, n_iter="auto")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_range_finder(X, size=2, n_iter=2, power_iteration_normalizer="qr")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_range_finder(X, size=2, n_iter=2, random_state=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_range_finder(X, 2, n_iter=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]

assert_type(randomized_svd(X, 2), tuple[onp.Array2D[_Floating], onp.Array1D[_Floating], onp.Array2D[_Floating]])
assert_type(
    randomized_svd(M=rows, n_components=np_int, **svd_options),
    tuple[onp.Array2D[_Floating], onp.Array1D[_Floating], onp.Array2D[_Floating]],
)
assert_type(
    randomized_svd(any_data, 2, **svd_options), tuple[onp.Array2D[_Floating], onp.Array1D[_Floating], onp.Array2D[_Floating]]
)

randomized_svd(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
randomized_svd(n_components=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
randomized_svd([0.5, 1.5], 2)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_svd(operator, 2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_svd(X, 0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_svd(X, 2, n_oversamples=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_svd(X, 2, n_iter="all")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_svd(X, 2, power_iteration_normalizer="qr")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_svd(X, 2, transpose="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_svd(X, 2, flip_sign="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_svd(X, 2, random_state=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_svd(X, 2, svd_lapack_driver="gesv")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
randomized_svd(X, 2, 10)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

assert_type(_randomized_svd(X, 2), tuple[onp.Array2D[Any], onp.Array1D[Any], onp.Array2D[Any]])
assert_type(
    _randomized_svd(M=any_data, n_components=np_int, **svd_options), tuple[onp.Array2D[Any], onp.Array1D[Any], onp.Array2D[Any]]
)
assert_type(_randomized_svd(operator, 2), tuple[onp.Array2D[Any], onp.Array1D[Any], onp.Array2D[Any]])

_randomized_svd(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_randomized_svd(n_components=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_randomized_svd(rows, 2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_svd(X, 0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_svd(X, 2, n_oversamples=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_svd(X, 2, n_iter="all")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_svd(X, 2, power_iteration_normalizer="qr")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_svd(X, 2, transpose="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_svd(X, 2, flip_sign="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_svd(X, 2, random_state=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_svd(X, 2, svd_lapack_driver="gesv")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_svd(X, 2, 10)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

assert_type(_randomized_eigsh(S, 2), tuple[onp.Array1D[Any], onp.Array2D[Any]])
assert_type(_randomized_eigsh(M=any_data, n_components=np_int, **eigh_options), tuple[onp.Array1D[Any], onp.Array2D[Any]])

_randomized_eigsh(S)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_randomized_eigsh(n_components=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_randomized_eigsh(rows, 2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_eigsh(operator, 2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_eigsh(S, 0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_eigsh(S, 2, n_oversamples=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_eigsh(S, 2, n_iter="all")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_eigsh(S, 2, power_iteration_normalizer="qr")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# this is documented, but it is not implemented
_randomized_eigsh(S, 2, selection="value")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_eigsh(S, 2, random_state=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_randomized_eigsh(S, 2, 10)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# The most common values and their counts, which are always `float64`.

assert_type(weighted_mode(y, weights), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(weighted_mode(a=rows, w=rows, axis=np_int), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(weighted_mode([4, 1, 4, 2], 1, axis=0), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(weighted_mode(X, np_float, axis=None), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])

weighted_mode(y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
weighted_mode("spam", 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
weighted_mode(y, "spam")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
weighted_mode(y, weights, axis=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
weighted_mode(y, weights, 0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# all of the combinations of the items of several arrays

assert_type(cartesian(([1, 2, 3], [4, 5], [6, 7])), onp.Array2D[Any])
assert_type(cartesian([y, labels]), onp.Array2D[Any])
assert_type(cartesian(arrays=[y, range(3)], out=None), onp.Array2D[Any])
assert_type(cartesian(y for _ in range(2)), onp.Array2D[Any])
assert_type(cartesian([y, y], out), onp.Array2D[np.int64])
assert_type(cartesian(arrays=(y, [0, 1, 2]), out=out), onp.Array2D[np.int64])

cartesian()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
cartesian(out=out)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-type, missing-argument]
cartesian([1, 2, 3])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cartesian([1, 2, 3], out)  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
cartesian([y, y], out=rows)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# the signs of the singular vectors, which are decided by `u` or by `v`

assert_type(svd_flip(U, Vt), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]])
assert_type(svd_flip(u=U_f32, v=Vt_f32, u_based_decision=True), tuple[onp.Array2D[np.float32], onp.Array2D[np.float32]])
assert_type(svd_flip(U, None), tuple[onp.Array2D[np.float64], None])
assert_type(svd_flip(u=U_f32, v=None, u_based_decision=True), tuple[onp.Array2D[np.float32], None])
assert_type(svd_flip(U, Vt_f32, False), tuple[onp.Array2D[np.float64], onp.Array2D[np.float32]])
assert_type(svd_flip(None, Vt, False), tuple[None, onp.Array2D[np.float64]])
assert_type(svd_flip(u=None, v=Vt_f32, u_based_decision=False), tuple[None, onp.Array2D[np.float32]])
assert_type(svd_flip(U, Vt, flag), tuple[onp.Array2D[np.float64], onp.Array2D[np.float64]])
assert_type(svd_flip(u=U_f32, v=Vt_f32, u_based_decision=flag), tuple[onp.Array2D[np.float32], onp.Array2D[np.float32]])

svd_flip(U)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
svd_flip(None, Vt)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
svd_flip(U, None, u_based_decision=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
svd_flip(U, None, u_based_decision=flag)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
svd_flip(None, Vt, u_based_decision=flag)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
svd_flip(rows, Vt)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
svd_flip(U, rows)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
svd_flip(rows, Vt, False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
svd_flip(U, Vt, "u")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# `softmax` keeps the dtype of an array, which cannot hold integers.

assert_type(softmax(X), onp.Array2D[np.float64])
assert_type(softmax(X=X_f32, copy=False), onp.Array2D[np.float32])
assert_type(softmax(rows), onp.Array2D[np.float64])
assert_type(softmax(X=(weights, weights), copy=flag), onp.Array2D[np.float64])

softmax()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
softmax(X_int)  # type: ignore[type-var]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
softmax([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
softmax(X, "no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
softmax(rows, "no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# the rest

assert_type(make_nonnegative(X), onp.Array2D[np.float64])
assert_type(make_nonnegative(X=X_csr, min_value=np_float), sp.csr_array[np.float64])
assert_type(make_nonnegative(X_csc), sp.csc_matrix[np.float32])
assert_type(make_nonnegative(X_f32, 0.5), onp.Array2D[np.float32])
assert_type(make_nonnegative(y, np_int), onp.Array1D[np.int64])

make_nonnegative()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
make_nonnegative(rows)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
make_nonnegative(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# what the function returns is not known
assert_type(_safe_accumulator_op(np.sum, X), Any)
assert_type(_safe_accumulator_op(np.matmul, X, X.T, dtype=np.float64), Any)
assert_type(_safe_accumulator_op(op=np.nansum, x=X_f32, axis=0), Any)

_safe_accumulator_op(np.sum)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_safe_accumulator_op("sum", X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_safe_accumulator_op(np.sum, rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the variance is not computed without a `last_variance`
assert_type(
    _incremental_mean_and_var(X, 0.0, 0.0, 0), tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], onp.Array1D[np.float64]]
)
assert_type(
    _incremental_mean_and_var(X, means, means, counts),
    tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], onp.Array1D[np.float64]],
)
assert_type(
    _incremental_mean_and_var(X_f32, means, [0.5, 1, 1.5], counts, weights_f32),
    tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], onp.Array1D[np.float64]],
)
assert_type(
    _incremental_mean_and_var(X=X, last_mean=[0, 1.5, 2], last_variance=np_float, last_sample_count=np_int, sample_weight=None),
    tuple[onp.Array1D[np.float64], onp.Array1D[np.float64], onp.Array1D[np.float64]],
)
assert_type(_incremental_mean_and_var(X, np_float, None, counts), tuple[onp.Array1D[np.float64], None, onp.Array1D[np.float64]])
assert_type(
    _incremental_mean_and_var(X=X, last_mean=means, last_variance=None, last_sample_count=0, sample_weight=weights_f32),
    tuple[onp.Array1D[np.float64], None, onp.Array1D[np.float64]],
)

_incremental_mean_and_var(X, means, means)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
_incremental_mean_and_var(rows, means, means, counts)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_incremental_mean_and_var(rows, means, None, counts)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_incremental_mean_and_var(X, None, means, counts)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_incremental_mean_and_var(X, None, None, counts)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_incremental_mean_and_var(X, means, "0", counts)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_incremental_mean_and_var(X, means, means, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_incremental_mean_and_var(X, means, None, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_incremental_mean_and_var(X, means, means, counts, [1, 2, 1])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_incremental_mean_and_var(X, means, None, counts, [1, 2, 1])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

assert_type(_deterministic_vector_sign_flip(X), onp.Array2D[np.float64])
assert_type(_deterministic_vector_sign_flip(u=X_f32), onp.Array2D[np.float32])

_deterministic_vector_sign_flip()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_deterministic_vector_sign_flip(rows)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]

assert_type(_nanaverage(X), float)
assert_type(_nanaverage(weights, [1, 0.5, 2]), float)
assert_type(_nanaverage(a=X_f32, weights=rows), float)
assert_type(_nanaverage(y, None), float)

_nanaverage()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_nanaverage(rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_nanaverage(weights, "1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_approximate_mode(y, 3, 0), onp.Array1D[np.int64])
assert_type(_approximate_mode(class_counts=y, n_draws=np_int, rng=None), onp.Array1D[np.int64])
assert_type(_approximate_mode(y, 3, np_int), onp.Array1D[np.int64])
assert_type(_approximate_mode(y, 3, np.random.RandomState(0)), onp.Array1D[np.int64])

_approximate_mode(y, 3)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_approximate_mode([4, 2], 3, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_approximate_mode(weights, 3, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_approximate_mode(y, 0.5, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_approximate_mode(y, 3, 0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# `safe_sqr` keeps the shape and the dtype of an array, and the format of sparse data in one of three formats.

assert_type(safe_sqr(X), onp.Array2D[np.float64])
assert_type(safe_sqr(X=y, copy=False), onp.Array1D[np.int64])
assert_type(safe_sqr(X_csr), sp.csr_array[np.float64])
assert_type(safe_sqr(X=X_csr_matrix, copy=flag), sp.csr_matrix[np.float64])
assert_type(safe_sqr(X_csc), sp.csc_matrix[np.float32])
assert_type(safe_sqr(X_csc_array), sp.csc_array[np.float64])
assert_type(safe_sqr(X_coo), sp.coo_array[np.int64])
assert_type(safe_sqr(X_coo_matrix), sp.coo_matrix[np.float64])
assert_type(safe_sqr(X_lil), Any)
assert_type(safe_sqr(X=X_lil_matrix, copy=flag), Any)
assert_type(safe_sqr(X_series), onp.ArrayND[Any])
assert_type(safe_sqr(rows), onp.ArrayND[Any])
assert_type(safe_sqr(X=[1, 2, 3], copy=flag), onp.ArrayND[Any])

safe_sqr()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
safe_sqr(3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sqr(labels)  # type: ignore[type-var]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sqr(X, copy="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sqr(X_csr, copy="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sqr(X_lil, copy="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sqr(rows, copy="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
safe_sqr(X, False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
safe_sqr(X_csr, False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
safe_sqr(X_lil, False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
safe_sqr(rows, False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
