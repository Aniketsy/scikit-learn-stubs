from typing import Any, assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import scipy.sparse as sp

import sklearn.utils.sparsefuncs
from sklearn.utils.sparsefuncs import (
    incr_mean_variance_axis,
    inplace_column_scale,
    inplace_csr_column_scale,
    inplace_row_scale,
    inplace_swap_column,
    inplace_swap_row,
    mean_variance_axis,
)

# the results of `mean_variance_axis` are `float32` or `float64`, like the data
type _Array = onp.Array1D[np.float32 | np.float64]
type _Two = tuple[_Array, _Array]
type _Three = tuple[_Array, _Array, _Array]
# the results of `incr_mean_variance_axis`
type _Updated = tuple[onp.Array1D[Any], onp.Array1D[Any], onp.Array1D[Any]]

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
mean: onp.Array1D[np.float64]
var: onp.Array1D[np.float64]
count: onp.Array1D[np.float64]
mean32: onp.Array1D[np.float32]
var32: onp.Array1D[np.float32]
count_int: onp.Array1D[np.int64]
np_count: np.int64
half: npt.NDArray[np.float16]
scale: onp.Array1D[np.float64]
scale32: onp.Array1D[np.float32]
scale_int: onp.Array1D[np.int64]
scale_complex: onp.Array1D[np.complex128]
flag: bool
np_flag: np.bool
unknown: Any
unknown_weights: Any
unknown_mean: Any
unknown_scale: Any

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
# this can make Python crash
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
# incr_mean_variance_axis

assert_type(incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=var, last_n=0), _Updated)
assert_type(incr_mean_variance_axis(X32, axis=1, last_mean=mean32, last_var=var32, last_n=2.5), _Updated)
assert_type(incr_mean_variance_axis(X_int, axis=0, last_mean=mean, last_var=var, last_n=count_int), _Updated)
assert_type(incr_mean_variance_axis(matrix, axis=0, last_mean=mean, last_var=var, last_n=np_count, weights=None), _Updated)
assert_type(incr_mean_variance_axis(X=array, axis=1, last_mean=mean, last_var=var, last_n=count, weights=weights), _Updated)
# with another float type, and an unknown number of dimensions
assert_type(incr_mean_variance_axis(X, axis=0, last_mean=half, last_var=half, last_n=half), _Updated)
# unlike in `mean_variance_axis`, the weights can also be a list, or an array of integers
assert_type(incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=var, last_n=0, weights=[1, 2, 1, 0.5]), _Updated)
assert_type(incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=var, last_n=0, weights=weights_int), _Updated)
# with data that have no type
assert_type(incr_mean_variance_axis(unknown, axis=0, last_mean=unknown_mean, last_var=var, last_n=unknown_mean), _Updated)
if sp.issparse(unknown):
    assert_type(incr_mean_variance_axis(unknown, axis=0, last_mean=mean, last_var=var, last_n=0), _Updated)
# after `mean_variance_axis`
first_mean, first_var, first_count = mean_variance_axis(X32, 0, return_sum_weights=True)
assert_type(incr_mean_variance_axis(X32, axis=0, last_mean=first_mean, last_var=first_var, last_n=first_count), _Updated)
# the results are the arguments of the next step
mean, var, count = incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=var, last_n=count)
mean32, var32, count = incr_mean_variance_axis(X32, axis=0, last_mean=mean32, last_var=var32, last_n=count)

# unlike in `mean_variance_axis`, the axis can only be passed by its name
incr_mean_variance_axis(X, 0, last_mean=mean, last_var=var, last_n=0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
incr_mean_variance_axis(axis=0, last_mean=mean, last_var=var, last_n=0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
incr_mean_variance_axis(X, last_mean=mean, last_var=var, last_n=0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
incr_mean_variance_axis(X, axis=0, last_var=var, last_n=0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_n=0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=var)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
incr_mean_variance_axis(dense, axis=0, last_mean=mean, last_var=var, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(None, axis=0, last_mean=mean, last_var=var, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(one_dimension, axis=0, last_mean=mean, last_var=var, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=-1, last_mean=mean, last_var=var, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=2, last_mean=mean, last_var=var, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=None, last_mean=mean, last_var=var, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the means and the variances have to be arrays of floats, with one dimension
incr_mean_variance_axis(X, axis=0, last_mean=0.0, last_var=var, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=0.0, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=0, last_mean=None, last_var=var, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=None, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=0, last_mean=[0.0, 0.0, 0.0, 0.0], last_var=var, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=[0.0, 0.0, 0.0, 0.0], last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=0, last_mean=dense, last_var=var, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=dense, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=weights_int, last_n=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# with means that are integers, scikit-learn would use 2 in place of 2.5
incr_mean_variance_axis(X, axis=0, last_mean=weights_int, last_var=var, last_n=2.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the count has to be a number, or an array of numbers with one dimension
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=var, last_n=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=var, last_n=[2, 2, 2, 2])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=var, last_n=dense)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the weights have to be numbers, with one dimension
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=var, last_n=0, weights=2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=var, last_n=0, weights="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=var, last_n=0, weights=[[1.0], [2.0], [1.0], [0.5]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=var, last_n=0, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
incr_mean_variance_axis(X, axis=0, last_mean=mean, last_var=var, last_n=0, return_sum_weights=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# inplace_column_scale

assert_type(inplace_column_scale(X, scale), None)
assert_type(inplace_column_scale(X32, scale32), None)
assert_type(inplace_column_scale(matrix, 1 / scale), None)
assert_type(inplace_column_scale(X=array, scale=scale), None)
# integers work as well, like in the example of the docstring
assert_type(inplace_column_scale(X_int, scale_int), None)
# with another float type, and an unknown number of dimensions
assert_type(inplace_column_scale(X, half), None)
# with data that have no type
assert_type(inplace_column_scale(unknown, unknown_scale), None)
if sp.issparse(unknown):
    assert_type(inplace_column_scale(unknown, scale), None)

inplace_column_scale(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_column_scale(scale=scale)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_column_scale(X, scale, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
inplace_column_scale(X, scale, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
inplace_column_scale(dense, scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_column_scale(None, scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_column_scale(one_dimension, scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the scale has to be an array of numbers, with one dimension
inplace_column_scale(X, [2.0, 3.0, 0.5, 1.0])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_column_scale(X, 2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_column_scale(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_column_scale(X, scale_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the largest number of each column of sparse data is sparse as well
inplace_column_scale(X, X.max(axis=0))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# this gives no error message, but wrong numbers
inplace_column_scale(X, dense)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# `X` itself is changed, so there is no result to go on with
inplace_column_scale(X, scale).toarray()  # type: ignore[attr-defined, func-returns-value]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# inplace_row_scale

assert_type(inplace_row_scale(X, scale), None)
assert_type(inplace_row_scale(X32, scale32), None)
assert_type(inplace_row_scale(matrix, 1 / scale), None)
assert_type(inplace_row_scale(X=array, scale=scale), None)
assert_type(inplace_row_scale(X_int, scale_int), None)
assert_type(inplace_row_scale(X, half), None)
assert_type(inplace_row_scale(unknown, unknown_scale), None)
if sp.issparse(unknown):
    assert_type(inplace_row_scale(unknown, scale), None)

inplace_row_scale(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_row_scale(scale=scale)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_row_scale(X, scale, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
inplace_row_scale(X, scale, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
inplace_row_scale(dense, scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_row_scale(None, scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_row_scale(one_dimension, scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_row_scale(X, [2.0, 3.0, 0.5, 1.0])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_row_scale(X, 2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_row_scale(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_row_scale(X, scale_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_row_scale(X, dense)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the sums of the rows of a `csr_matrix` are a `np.matrix`, which has two dimensions
inplace_row_scale(X, X.sum(axis=1))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_row_scale(X, X.max(axis=1))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_row_scale(X, scale).toarray()  # type: ignore[attr-defined, func-returns-value]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# inplace_csr_column_scale

assert_type(inplace_csr_column_scale(X, scale), None)
assert_type(inplace_csr_column_scale(X_int, scale_int), None)
assert_type(inplace_csr_column_scale(X=X, scale=scale32), None)
assert_type(inplace_csr_column_scale(X, half), None)
assert_type(inplace_csr_column_scale(unknown, unknown_scale), None)
# the type-checkers have to know the format
if sp.issparse(unknown) and unknown.format == "csr":
    assert_type(inplace_csr_column_scale(unknown, scale), None)
inplace_csr_column_scale(matrix, scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_column_scale(array, scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# CSC data give no error message, but wrong numbers
inplace_csr_column_scale(X32, scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_column_scale(X.tocsc(), scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_column_scale(X.T, scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

inplace_csr_column_scale(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_csr_column_scale(scale=scale)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_csr_column_scale(X, scale, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
inplace_csr_column_scale(X, scale, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
inplace_csr_column_scale(dense, scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_column_scale(None, scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_column_scale(one_dimension, scale)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_column_scale(X, [2.0, 3.0, 0.5, 1.0])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_column_scale(X, 2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_column_scale(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_column_scale(X, scale_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_column_scale(X, dense)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_column_scale(X, X.max(axis=0))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_column_scale(X, scale).toarray()  # type: ignore[attr-defined, func-returns-value]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# inplace_swap_row

assert_type(inplace_swap_row(X, 0, 1), None)
assert_type(inplace_swap_row(X32, np_count, 0), None)
assert_type(inplace_swap_row(matrix, 0, np_count), None)
assert_type(inplace_swap_row(X=array, m=0, n=-1), None)
assert_type(inplace_swap_row(X_int, X_int.shape[0] - 1, 0), None)
assert_type(inplace_swap_row(unknown, 0, 1), None)
if sp.issparse(unknown):
    assert_type(inplace_swap_row(unknown, 0, 1), None)

inplace_swap_row(X, 0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_swap_row(X, n=1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_swap_row(m=0, n=1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_swap_row(X, 0, 1, 2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
inplace_swap_row(X, 0, 1, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
inplace_swap_row(dense, 0, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_row(None, 0, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_row(one_dimension, 0, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# only one row can be swapped with another one, and not several at once
inplace_swap_row(X, scale_int, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_row(X, 0, scale_int)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_row(X, [0, 1], 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_row(X, 0, [0, 1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_row(X, 0.0, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_row(X, 0, 1.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_row(X, None, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_row(X, 0, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_row(X, "a", 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_row(X, 0, "b")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_row(X, 0, 1).toarray()  # type: ignore[attr-defined, func-returns-value]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# inplace_swap_column

assert_type(inplace_swap_column(X, 0, 1), None)
assert_type(inplace_swap_column(X32, np_count, 0), None)
assert_type(inplace_swap_column(matrix, 0, np_count), None)
assert_type(inplace_swap_column(X=array, m=0, n=-1), None)
assert_type(inplace_swap_column(X_int, X_int.shape[1] - 1, 0), None)
assert_type(inplace_swap_column(unknown, 0, 1), None)
if sp.issparse(unknown):
    assert_type(inplace_swap_column(unknown, 0, 1), None)

inplace_swap_column(X32, 0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_swap_column(X32, n=1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_swap_column(m=0, n=1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_swap_column(X32, 0, 1, 2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
inplace_swap_column(X32, 0, 1, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
inplace_swap_column(dense, 0, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_column(None, 0, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_column(one_dimension, 0, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_column(X32, scale_int, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_column(X32, 0, scale_int)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_column(X32, [0, 1], 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_column(X32, 0, [0, 1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_column(X32, 0.0, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_column(X32, 0, 1.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_column(X32, None, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_column(X32, 0, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_column(X32, "a", 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_column(X32, 0, "b")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_swap_column(X32, 0, 1).toarray()  # type: ignore[attr-defined, func-returns-value]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# the names that are not stubbed yet

assert_type(sklearn.utils.sparsefuncs.does_not_exist, Any)
