from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

import sklearn.utils.sparsefuncs_fast
from sklearn.utils.sparsefuncs_fast import inplace_csr_row_normalize_l1, inplace_csr_row_normalize_l2

X: sp.csr_matrix[np.float64]
X32: sp.csr_array[np.float32]
X_int: sp.csr_matrix[np.int64]
X_csc: sp.csc_matrix[np.float64]
any_dtype: sp.csr_matrix[Any]
matrix: sp.spmatrix
array: sp.sparray
one_dimension: sp.csr_array[np.float64, tuple[int]]
dense: onp.Array2D[np.float64]
unknown: Any

###
# inplace_csr_row_normalize_l1

assert_type(inplace_csr_row_normalize_l1(X), None)
assert_type(inplace_csr_row_normalize_l1(X32), None)
assert_type(inplace_csr_row_normalize_l1(X=any_dtype), None)
assert_type(inplace_csr_row_normalize_l1(unknown), None)
# integers can't be divided in place, so they have to be converted first
assert_type(inplace_csr_row_normalize_l1(X_int.astype(np.float64)), None)
inplace_csr_row_normalize_l1(X_int)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the type-checkers have to know the format
if sp.issparse(unknown) and unknown.format == "csr":
    assert_type(inplace_csr_row_normalize_l1(unknown), None)
inplace_csr_row_normalize_l1(matrix)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l1(array)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# CSC data give wrong numbers without an error message, or can make Python crash
inplace_csr_row_normalize_l1(X_csc)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l1(X32.tocsc())  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l1(X.T)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

inplace_csr_row_normalize_l1()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_csr_row_normalize_l1(X, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
inplace_csr_row_normalize_l1(X, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
inplace_csr_row_normalize_l1(X.tocoo())  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l1(one_dimension)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l1(dense)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l1([[1.0, 0.0], [0.0, 2.0]])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l1(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# `X` itself is changed, so there is no result to go on with
inplace_csr_row_normalize_l1(X).toarray()  # type: ignore[attr-defined, func-returns-value]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# inplace_csr_row_normalize_l2

assert_type(inplace_csr_row_normalize_l2(X), None)
assert_type(inplace_csr_row_normalize_l2(X32), None)
assert_type(inplace_csr_row_normalize_l2(X=any_dtype), None)
assert_type(inplace_csr_row_normalize_l2(unknown), None)
# integers can't be divided in place, so they have to be converted first
assert_type(inplace_csr_row_normalize_l2(X_int.astype(np.float64)), None)
inplace_csr_row_normalize_l2(X_int)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the type-checkers have to know the format
if sp.issparse(unknown) and unknown.format == "csr":
    assert_type(inplace_csr_row_normalize_l2(unknown), None)
inplace_csr_row_normalize_l2(matrix)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l2(array)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# CSC data give wrong numbers without an error message, or can make Python crash
inplace_csr_row_normalize_l2(X_csc)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l2(X32.tocsc())  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l2(X.T)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

inplace_csr_row_normalize_l2()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
inplace_csr_row_normalize_l2(X, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
inplace_csr_row_normalize_l2(X, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
inplace_csr_row_normalize_l2(X.tocoo())  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l2(one_dimension)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l2(dense)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l2([[1.0, 0.0], [0.0, 2.0]])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
inplace_csr_row_normalize_l2(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# `X` itself is changed, so there is no result to go on with
inplace_csr_row_normalize_l2(X).toarray()  # type: ignore[attr-defined, func-returns-value]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# the names that are not stubbed yet

assert_type(sklearn.utils.sparsefuncs_fast.does_not_exist, Any)
