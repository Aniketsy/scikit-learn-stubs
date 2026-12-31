from typing import Any, Self, assert_type, override

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

import sklearn.preprocessing._label
from sklearn._typing import ToLabel1D
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.preprocessing import *
from sklearn.utils import Tags

# a series, e.g. of pandas: it has a length, and can be converted to an array
class _Series:
    def __len__(self, /) -> int: ...
    def __array__(self, /) -> onp.Array1D[Any]: ...

y: onp.Array1D[np.int64]
y_float: onp.Array1D[np.float32]
y_bool: onp.Array1D[np.bool]
y_str: onp.Array1D[np.str_]
y_object: onp.Array1D[np.object_]
y_nd: onp.ArrayND[Any]
# a column is accepted as well, with a warning
y_column: onp.Array2D[np.int64]
names: list[str]
numbers: list[float]
series: _Series

codes: onp.Array1D[np.uint8]
codes_bool: onp.Array1D[np.bool]
codes_float: onp.Array1D[np.float64]
codes_nd: onp.ArrayND[Any]
code_list: list[int]
code_rows: list[list[int]]
code_series: _Series

X: onp.Array2D[np.float64]
X_csr: sp.csr_array[np.int64]
X_coo_matrix: sp.coo_matrix[np.int64]
rows: list[list[str]]
weights: onp.Array1D[np.float64]

encoder: LabelEncoder

###
# creating an encoder: it has no parameters

assert_type(LabelEncoder(), LabelEncoder)
assert_type(clone(encoder), LabelEncoder)

LabelEncoder(names)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
LabelEncoder(classes=names)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

encoder_bases: tuple[TransformerMixin, BaseEstimator] = (encoder, encoder)

###
# learning the labels

assert_type(encoder.fit(y), LabelEncoder)
assert_type(encoder.fit(y_float), LabelEncoder)
assert_type(encoder.fit(y_bool), LabelEncoder)
assert_type(encoder.fit(y_str), LabelEncoder)
assert_type(encoder.fit(y_object), LabelEncoder)
assert_type(encoder.fit(y_nd), LabelEncoder)
assert_type(encoder.fit(y_column), LabelEncoder)
assert_type(encoder.fit(names), LabelEncoder)
assert_type(encoder.fit(numbers), LabelEncoder)
assert_type(encoder.fit(("cat", "dog")), LabelEncoder)
assert_type(encoder.fit(range(2)), LabelEncoder)
assert_type(encoder.fit(y=series), LabelEncoder)

encoder.fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
encoder.fit(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit({"cat", "dog"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit(rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit(code_rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit(X_coo_matrix)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit(X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
encoder.fit(X=names)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument, unexpected-keyword]
encoder.fit(y, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

assert_type(encoder.classes_, onp.Array1D[Any])

encoder.classes  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
encoder.n_features_in_  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# encoding the labels: the result has one dimension

assert_type(encoder.transform(y), onp.Array1D[Any])
assert_type(encoder.transform(y_float), onp.Array1D[Any])
assert_type(encoder.transform(y_bool), onp.Array1D[Any])
assert_type(encoder.transform(y_str), onp.Array1D[Any])
assert_type(encoder.transform(y_object), onp.Array1D[Any])
assert_type(encoder.transform(y_nd), onp.Array1D[Any])
assert_type(encoder.transform(y_column), onp.Array1D[Any])
assert_type(encoder.transform(names), onp.Array1D[Any])
assert_type(encoder.transform(numbers), onp.Array1D[Any])
assert_type(encoder.transform(("cat", "dog")), onp.Array1D[Any])
assert_type(encoder.transform(range(2)), onp.Array1D[Any])
assert_type(encoder.transform(y=series), onp.Array1D[Any])

encoder.transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
encoder.transform(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.transform(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.transform({"cat", "dog"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.transform(rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.transform(code_rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.transform(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.transform(X_coo_matrix)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.transform(X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
encoder.transform(X=names)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument, unexpected-keyword]
encoder.transform(y, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

assert_type(encoder.fit_transform(y), onp.Array1D[Any])
assert_type(encoder.fit_transform(y_float), onp.Array1D[Any])
assert_type(encoder.fit_transform(y_bool), onp.Array1D[Any])
assert_type(encoder.fit_transform(y_str), onp.Array1D[Any])
assert_type(encoder.fit_transform(y_object), onp.Array1D[Any])
assert_type(encoder.fit_transform(y_nd), onp.Array1D[Any])
assert_type(encoder.fit_transform(y_column), onp.Array1D[Any])
assert_type(encoder.fit_transform(names), onp.Array1D[Any])
assert_type(encoder.fit_transform(numbers), onp.Array1D[Any])
assert_type(encoder.fit_transform(("cat", "dog")), onp.Array1D[Any])
assert_type(encoder.fit_transform(range(2)), onp.Array1D[Any])
assert_type(encoder.fit_transform(y=series), onp.Array1D[Any])

encoder.fit_transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
encoder.fit_transform(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit_transform(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit_transform({"cat", "dog"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit_transform(rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit_transform(code_rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit_transform(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit_transform(X_coo_matrix)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit_transform(X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
encoder.fit_transform(X=names)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument, unexpected-keyword]
encoder.fit_transform(y, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

encoder.transform(names).to_numpy()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
encoder.fit_transform(names).to_numpy()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# decoding them: this takes the integers

assert_type(encoder.inverse_transform(y), onp.Array1D[Any])
assert_type(encoder.inverse_transform(codes), onp.Array1D[Any])
assert_type(encoder.inverse_transform(codes_bool), onp.Array1D[Any])
assert_type(encoder.inverse_transform(codes_nd), onp.Array1D[Any])
assert_type(encoder.inverse_transform(y_column), onp.Array1D[Any])
assert_type(encoder.inverse_transform(code_list), onp.Array1D[Any])
assert_type(encoder.inverse_transform((0, 1)), onp.Array1D[Any])
assert_type(encoder.inverse_transform(range(2)), onp.Array1D[Any])
assert_type(encoder.inverse_transform(y=code_series), onp.Array1D[Any])
assert_type(encoder.inverse_transform(encoder.fit_transform(names)), onp.Array1D[Any])

encoder.inverse_transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
encoder.inverse_transform(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform(0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform({0, 1})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform(codes_float)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform(y_str)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform(y_object)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform(code_rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform(X_coo_matrix)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform(X, y)  # type: ignore[arg-type, call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count, bad-argument-type]
encoder.inverse_transform(X=codes)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument, unexpected-keyword]
encoder.inverse_transform(codes).to_numpy()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# its other methods

assert_type(encoder.__sklearn_tags__(), Tags)

# unlike the scalers, it has no `partial_fit`, and no names of features
encoder.partial_fit(y)  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
encoder.get_feature_names_out()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# what a subclass can use and replace

class _Padded(LabelEncoder):
    unknown: str

    def __init__(self, /, unknown: str = "?") -> None: ...
    @override
    def fit(self, /, y: ToLabel1D | None) -> Self: ...
    @override
    def transform(self, /, y: Any) -> Any: ...
    @override
    def inverse_transform(self, /, y: Any) -> Any: ...

# this one replaces nothing
class _Plain(LabelEncoder): ...

padded: _Padded
plain: _Plain

assert_type(padded.fit(None), _Padded)
assert_type(padded.fit(names).unknown, str)
assert_type(padded.transform(names), Any)
assert_type(padded.inverse_transform(codes), Any)
assert_type(plain.fit(names), _Plain)
assert_type(plain.fit_transform(names), onp.Array1D[Any])

###
# the names that aren't stubbed yet are `Any`

assert_type(sklearn.preprocessing._label.does_not_exist, Any)
