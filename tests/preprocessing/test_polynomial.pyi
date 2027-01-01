from itertools import chain
from typing import Any, Literal, assert_type, override

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

import sklearn.preprocessing._polynomial
from sklearn._typing import Bool, Int, Sparse
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin, clone
from sklearn.preprocessing import *
from sklearn.preprocessing._polynomial import _create_expansion
from sklearn.utils import Tags

# a dataframe, e.g. of pandas: it has a length, and can be converted to an array
class _DataFrame:
    def __len__(self, /) -> int: ...
    def __array__(self, /) -> onp.Array2D[Any]: ...

# the new features of sparse data: a sparse matrix, or a sparse array with `sklearn.set_config(sparse_interface="sparray")`
type _CSR = sp.csr_matrix[Any] | sp.csr_array[Any]
type _CSC = sp.csc_matrix[Any] | sp.csc_array[Any]

X: onp.Array2D[np.float64]
X_int: onp.Array2D[np.int64]
X_nd: onp.ArrayND[np.float32]
rows: list[list[float]]
df: _DataFrame
X_any: Any

X_csr: sp.csr_matrix[np.float32]
X_csc: sp.csc_matrix[np.float64]
X_csr_array: sp.csr_array[np.float64]
X_csc_array: sp.csc_array[np.float32]
X_coo_array: sp.coo_array[np.int64]
X_sparse: Sparse
X_mixed: onp.Array2D[np.float64] | sp.csr_matrix[np.float64]
X_csr_or_csc: sp.csr_matrix[np.float64] | sp.csc_array[np.float64]

y: onp.Array1D[np.int64]
weights: onp.Array1D[np.float64]
names: list[str]
names_tuple: tuple[str, ...]
names_array: onp.Array1D[np.str_]
names_object: onp.Array1D[np.object_]
name: str
flag: bool
np_flag: np.bool
np_int: np.int64
np_float: np.float32
degree: int
pair: tuple[int, int]
np_pair: tuple[np.int64, np.int32]
some_degrees: tuple[int, ...]
np_degrees: onp.Array1D[np.int64]
powers: onp.Array2D[np.intp]

poly: PolynomialFeatures

###
# `PolynomialFeatures`: creating it

assert_type(PolynomialFeatures(), PolynomialFeatures)
assert_type(PolynomialFeatures(3), PolynomialFeatures)
assert_type(PolynomialFeatures(degree), PolynomialFeatures)
assert_type(PolynomialFeatures(np_int), PolynomialFeatures)
assert_type(PolynomialFeatures(degree=2), PolynomialFeatures)
assert_type(PolynomialFeatures(degree=np_int), PolynomialFeatures)
# the smallest and the largest degree
assert_type(PolynomialFeatures((1, 3)), PolynomialFeatures)
assert_type(PolynomialFeatures((np_int, 3)), PolynomialFeatures)
assert_type(PolynomialFeatures((1, np_int)), PolynomialFeatures)
assert_type(PolynomialFeatures(pair), PolynomialFeatures)
assert_type(PolynomialFeatures(np_pair), PolynomialFeatures)
assert_type(PolynomialFeatures(degree=(0, 2), interaction_only=True, include_bias=False, order="F"), PolynomialFeatures)
assert_type(PolynomialFeatures(2, interaction_only=flag, include_bias=flag, order="C"), PolynomialFeatures)
assert_type(PolynomialFeatures(interaction_only=np_flag, include_bias=np_flag), PolynomialFeatures)
assert_type(PolynomialFeatures(interaction_only=True), PolynomialFeatures)
assert_type(PolynomialFeatures(include_bias=False), PolynomialFeatures)
assert_type(PolynomialFeatures(order="F"), PolynomialFeatures)
assert_type(clone(poly), PolynomialFeatures)
assert_type(sklearn.preprocessing._polynomial.PolynomialFeatures(), PolynomialFeatures)

PolynomialFeatures(2.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(np_float)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures("2")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(np_flag)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(degree=name)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures((1, 2, 3))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures((2,))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures((1.5, 2))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures((1, 2.5))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures((None, 2))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures((1, None))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures((name, 2))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures((1, name))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(some_degrees)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(2, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
PolynomialFeatures(interaction_only=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(interaction_only=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(interaction_only="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(include_bias=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(include_bias=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(include_bias="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(order="K")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(order="c")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(order=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(order=name)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(order=True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(degrees=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
PolynomialFeatures(random_state=0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# scikit-learn also accepts a list or an array of two degrees, but it only documents the tuple
PolynomialFeatures([1, 3])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures(np_degrees)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the class has no type parameter: the kind of the result only depends on the data
PolynomialFeatures[onp.Array2D[np.float64]]  # type: ignore[misc]  # pyright: ignore[reportInvalidTypeArguments]  # pyrefly: ignore[bad-specialization]

assert_type(poly.degree, Int | tuple[Int, Int])
assert_type(poly.interaction_only, Bool)
assert_type(poly.include_bias, Bool)
assert_type(poly.order, Literal["C", "F"])

poly_bases: tuple[TransformerMixin, BaseEstimator] = (poly, poly)
# unlike a scaler, it makes new features
one_to_one: OneToOneFeatureMixin = poly  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]

###
# fitting it

assert_type(poly.fit(X), PolynomialFeatures)
assert_type(poly.fit(X_nd), PolynomialFeatures)
assert_type(poly.fit(X_int, y), PolynomialFeatures)
assert_type(poly.fit(rows, None), PolynomialFeatures)
assert_type(poly.fit(X=df, y=names), PolynomialFeatures)
assert_type(poly.fit(X_csr), PolynomialFeatures)
assert_type(poly.fit(X_csc_array, y), PolynomialFeatures)
assert_type(poly.fit(X_coo_array), PolynomialFeatures)
assert_type(poly.fit(X_sparse), PolynomialFeatures)
assert_type(poly.fit(X_mixed), PolynomialFeatures)
assert_type(poly.fit(X_any), PolynomialFeatures)

poly.fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
poly.fit(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
poly.fit([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
poly.fit(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
poly.fit([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
poly.fit(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
poly.fit(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# not reported: an array with one dimension. The stubs count the dimensions of a list, but not the ones of an array.
assert_type(poly.fit(weights), PolynomialFeatures)

assert_type(poly.n_features_in_, int)
assert_type(poly.feature_names_in_, onp.Array1D[np.object_])
assert_type(poly.n_output_features_, int)
assert_type(poly.powers_, onp.Array2D[np.intp])

# `powers_` is computed from the parameters each time, so it cannot be set
poly.powers_ = powers  # type: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]  # pyrefly: ignore[read-only]
poly.powers_()  # type: ignore[operator]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[not-callable]
poly.powers  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
poly.n_input_features_  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
poly.n_output_features  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# making the new features: an array, or sparse data for sparse data. The CSC format is kept, and the others become CSR

assert_type(poly.transform(X), onp.Array2D[Any])
assert_type(poly.transform(X_nd), onp.Array2D[Any])
assert_type(poly.transform(X_int), onp.Array2D[Any])
assert_type(poly.transform(rows), onp.Array2D[Any])
assert_type(poly.transform(X=df), onp.Array2D[Any])
# whether it is a sparse matrix or a sparse array depends on an option of scikit-learn, and not on the data
assert_type(poly.transform(X_csr), _CSR)
assert_type(poly.transform(X=X_csr), sp.csr_matrix[Any] | sp.csr_array[Any])
assert_type(poly.transform(X_csr_array), _CSR)
assert_type(poly.transform(X=X_coo_array), sp.csr_matrix[Any] | sp.csr_array[Any])
assert_type(poly.transform(X_csc), _CSC)
assert_type(poly.transform(X=X_csc), sp.csc_matrix[Any] | sp.csc_array[Any])
assert_type(poly.transform(X_csc_array), _CSC)
assert_type(poly.transform(X=X_csc_array), sp.csc_matrix[Any] | sp.csc_array[Any])
assert_type(poly.transform(X_mixed), onp.Array2D[Any] | _CSR)
# a limit: if the format is not known, the stubs say CSR. At runtime, data in the CSC format gives CSC.
assert_type(poly.transform(X_sparse), _CSR)
assert_type(poly.transform(X_csr_or_csc), _CSR)
assert_type(poly.transform(X_any), Any)

poly.transform()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
poly.transform(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
poly.transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
poly.transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
poly.transform([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
poly.transform(X, y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
poly.transform(X, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
poly.transform(X_csr, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
poly.transform(X_csc, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
poly.transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
# not reported: an array with one dimension
assert_type(poly.transform(weights), onp.Array2D[Any])

assert_type(poly.fit_transform(X), onp.Array2D[Any])
assert_type(poly.fit_transform(X_nd), onp.Array2D[Any])
assert_type(poly.fit_transform(X_int, y), onp.Array2D[Any])
assert_type(poly.fit_transform(rows, None), onp.Array2D[Any])
assert_type(poly.fit_transform(X=df, y=names), onp.Array2D[Any])
assert_type(poly.fit_transform(X_csr), _CSR)
assert_type(poly.fit_transform(X_csr, y), sp.csr_matrix[Any] | sp.csr_array[Any])
assert_type(poly.fit_transform(X=X_csr_array, y=names), _CSR)
assert_type(poly.fit_transform(X_coo_array, None), _CSR)
assert_type(poly.fit_transform(X_csc), _CSC)
assert_type(poly.fit_transform(X_csc, y), sp.csc_matrix[Any] | sp.csc_array[Any])
assert_type(poly.fit_transform(X=X_csc_array, y=names), _CSC)
assert_type(poly.fit_transform(X_csc_array, None), _CSC)
assert_type(poly.fit_transform(X_mixed, y), onp.Array2D[Any] | _CSR)
assert_type(poly.fit_transform(X_sparse, y), _CSR)
assert_type(poly.fit_transform(X_csr_or_csc, y), _CSR)
assert_type(poly.fit_transform(X_any, y), Any)

poly.fit_transform()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
poly.fit_transform(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
poly.fit_transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
poly.fit_transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
poly.fit_transform([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
poly.fit_transform(X, y, weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
poly.fit_transform(X, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
poly.fit_transform(X_csr, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
poly.fit_transform(X_csc, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
poly.fit_transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
# not reported: an array with one dimension
assert_type(poly.fit_transform(weights), onp.Array2D[Any])

# an array of new features can replace the data
X_new: onp.Array2D[np.float64] = poly.fit_transform(X)
# sparse ones cannot: they can be of the other class
X_csr_new: sp.csr_matrix[np.float32] = poly.fit_transform(X_csr)  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
X_csr_array_new: sp.csr_array[np.float64] = poly.fit_transform(X_csr_array)  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
X_csc_new: sp.csc_matrix[np.float64] = poly.transform(X_csc)  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
X_csc_array_new: sp.csc_array[np.float32] = poly.transform(X_csc_array)  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
X_csr_either: sp.csr_matrix[np.float32] | sp.csr_array[np.float32] = poly.fit_transform(X_csr)
X_csc_either: sp.csc_matrix[np.float64] | sp.csc_array[np.float64] = poly.transform(X_csc)

# after this, the result is a dataframe
assert_type(poly.set_output(transform="pandas").fit_transform(df).columns, Any)
assert_type(poly.set_output(transform="default").fit_transform(df), onp.Array2D[Any])

###
# the names of the new features, and its other methods

assert_type(poly.get_feature_names_out(), onp.Array1D[np.object_])
assert_type(poly.get_feature_names_out(names), onp.Array1D[np.object_])
assert_type(poly.get_feature_names_out(names_tuple), onp.Array1D[np.object_])
assert_type(poly.get_feature_names_out(names_array), onp.Array1D[np.object_])
assert_type(poly.get_feature_names_out(names_object), onp.Array1D[np.object_])
assert_type(poly.get_feature_names_out(None), onp.Array1D[np.object_])
assert_type(poly.get_feature_names_out(input_features=names), onp.Array1D[np.object_])

poly.get_feature_names_out(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
poly.get_feature_names_out([1, 2])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
poly.get_feature_names_out(X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
poly.get_feature_names_out(names, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
poly.get_feature_names_out(input_feature=names)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
poly.get_feature_names()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

assert_type(poly.__sklearn_tags__(), Tags)

# it cannot turn the new features back into the data, and it cannot be fitted in batches
poly.inverse_transform(X)  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
poly.partial_fit(X)  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
# like most scalers, it does not support callbacks
poly.set_callbacks()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# what a subclass can use and replace

class _Scaled(PolynomialFeatures):
    _parameter_constraints: dict[str, Any] = ...

    factor: float

    def __init__(self, /, degree: int = 2, *, include_bias: bool = True, factor: float = 0.5) -> None: ...
    @override
    def transform(self, /, X: Any) -> Any: ...
    @override
    def fit_transform(self, /, X: Any, y: object = None, **fit_params: Any) -> Any: ...

# this one replaces nothing
class _Plain(PolynomialFeatures): ...

scaled: _Scaled
plain: _Plain

assert_type(scaled.fit(X), _Scaled)
assert_type(scaled.transform(X), Any)
assert_type(plain.fit(X), _Plain)
assert_type(plain.fit_transform(X), onp.Array2D[Any])
assert_type(plain.fit_transform(X_csc), _CSC)
assert_type(plain.powers_, onp.Array2D[np.intp])

assert_type(PolynomialFeatures._parameter_constraints, dict[str, Any])
assert_type(poly._min_degree, Int)
assert_type(poly._max_degree, Int)
assert_type(poly._n_out_full, int)

# the new features as products of features, and their number: these two can be called without an object
assert_type(PolynomialFeatures._combinations(3, 0, 2, False, True), chain[tuple[int, ...]])
assert_type(PolynomialFeatures._combinations(3, np_int, np_int, np_flag, np_flag), chain[tuple[int, ...]])
assert_type(
    poly._combinations(poly.n_features_in_, poly._min_degree, poly._max_degree, poly.interaction_only, poly.include_bias),
    chain[tuple[int, ...]],
)
assert_type(
    plain._combinations(n_features=3, min_degree=0, max_degree=degree, interaction_only=flag, include_bias=flag),
    chain[tuple[int, ...]],
)
assert_type(PolynomialFeatures._num_combinations(3, 0, 2, False, True), int)
assert_type(PolynomialFeatures._num_combinations(3, np_int, np_int, np_flag, np_flag), int)
assert_type(
    poly._num_combinations(poly.n_features_in_, poly._min_degree, poly._max_degree, poly.interaction_only, poly.include_bias), int
)
assert_type(plain._num_combinations(n_features=3, min_degree=0, max_degree=degree, interaction_only=flag, include_bias=flag), int)

PolynomialFeatures._combinations(3, 0, 2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
PolynomialFeatures._combinations(name, 0, 2, False, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures._combinations(3, 1.5, 2, False, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures._combinations(3, 0, 2.5, False, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures._combinations(3, 0, 2, 1, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures._combinations(3, 0, 2, False, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures._num_combinations(3, 0, 2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
PolynomialFeatures._num_combinations(name, 0, 2, False, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures._num_combinations(3, 1.5, 2, False, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures._num_combinations(3, 0, 2.5, False, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures._num_combinations(3, 0, 2, 1, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PolynomialFeatures._num_combinations(3, 0, 2, False, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the helper for sparse data: it gives the new features of one degree, or `None` if there are none
assert_type(_create_expansion(X_csr, flag, 2, 3), _CSR | None)
assert_type(_create_expansion(X_csr_array, np_flag, 3, 3, 4), sp.csr_matrix[Any] | sp.csr_array[Any] | None)
assert_type(_create_expansion(X=X_csr, interaction_only=True, deg=2, n_features=3, cumulative_size=0), _CSR | None)

_create_expansion(X, flag, 2, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_create_expansion(X_csc, flag, 2, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_create_expansion(X_csr, 1, 2, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_create_expansion(X_csr, flag, 2.5, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_create_expansion(X_csr, flag, 2, name)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_create_expansion(X_csr, flag, 2, 3, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_create_expansion(X_csr, flag, 2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

###
# the names that aren't stubbed yet are `Any`

assert_type(sklearn.preprocessing._polynomial.does_not_exist, Any)
