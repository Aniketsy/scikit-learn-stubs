from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

import sklearn.utils.sparsefuncs
from sklearn.utils.sparsefuncs import mean_variance_axis

# the results are `float32` or `float64`, like the data
type _Array = onp.Array1D[np.float32 | np.float64]
type _Two = tuple[_Array, _Array]
type _Three = tuple[_Array, _Array, _Array]

X: sp.csr_matrix[np.float64]
X32: sp.csc_array[np.float32]
X_int: sp.csr_array[np.int64]
matrix: sp.spmatrix
array: sp.sparray
one_dimension: sp.csr_array[np.float64, tuple[int]]
dense: onp.Array2D[np.float64]
weights: onp.Array1D[np.float64]
weights32: onp.Array1D[np.float32]
weights_int: onp.Array1D[np.int64]
flag: bool
np_flag: np.bool
unknown: Any
unknown_weights: Any

###
# mean_variance_axis

assert_type(mean_variance_axis(X, 0), _Two)
assert_type(mean_variance_axis(X32, 1, weights32), _Two)
assert_type(mean_variance_axis(X_int, axis=0, weights=weights), _Two)
assert_type(mean_variance_axis(matrix, 0, None, False), _Two)
assert_type(mean_variance_axis(X=array, axis=1, weights=None, return_sum_weights=False), _Two)
# with the sums of the weights
assert_type(mean_variance_axis(X, 0, weights, True), _Three)
assert_type(mean_variance_axis(X32, 1, weights32, True), _Three)
assert_type(mean_variance_axis(matrix, 0, None, True), _Three)
assert_type(mean_variance_axis(array, 1, None, True), _Three)
assert_type(mean_variance_axis(matrix, 0, return_sum_weights=True), _Three)
assert_type(mean_variance_axis(X=array, axis=1, return_sum_weights=True), _Three)
assert_type(mean_variance_axis(X=X, axis=0, weights=weights, return_sum_weights=True), _Three)
# with a flag that is only known when the program runs
assert_type(mean_variance_axis(X, 0, weights, flag), _Two | _Three)
assert_type(mean_variance_axis(X32, 1, weights32, np_flag), _Two | _Three)
assert_type(mean_variance_axis(matrix, 0, return_sum_weights=flag), _Two | _Three)
assert_type(mean_variance_axis(X=array, axis=1, weights=None, return_sum_weights=np_flag), _Two | _Three)
# with data that have no type, e.g. from an estimator without stubs
assert_type(mean_variance_axis(unknown, 0), _Two)
assert_type(mean_variance_axis(unknown, 0, unknown_weights, return_sum_weights=True), _Three)
# now the type-checkers know that the data are sparse, but not the format
if sp.issparse(unknown):
    assert_type(mean_variance_axis(unknown, axis=0), _Two)

mean_variance_axis(X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(dense, 0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis([[1.0, 0.0], [0.0, 2.0]], 0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(None, 0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# this makes Python crash
mean_variance_axis(one_dimension, 0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# numpy takes -1 for the last axis, scikit-learn does not
mean_variance_axis(X, -1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, 2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the weights have to be an array of floats, with one dimension
mean_variance_axis(X, 0, [1.0, 2.0, 3.0, 4.0])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, 0, weights_int)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, 0, dense)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, 0, 2.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, 0, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, 0, None, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, 0, return_sum_weights="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, 0, None, True, 1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

# the same with the sums of the weights
mean_variance_axis(dense, 0, None, True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(one_dimension, 0, None, True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, -1, None, True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, 0, weights_int, True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, return_sum_weights=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(dense, 0, return_sum_weights=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(one_dimension, 0, return_sum_weights=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, -1, return_sum_weights=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mean_variance_axis(X, 0, weights_int, return_sum_weights=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# the names that are not stubbed yet

assert_type(sklearn.utils.sparsefuncs.does_not_exist, Any)
