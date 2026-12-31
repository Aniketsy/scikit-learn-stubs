from collections.abc import Callable, Sequence
from typing import Any, Literal, Self, assert_type, override

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

import sklearn.preprocessing._encoders
from sklearn._typing import Bool, Int, Sparse, ToCategory1D, ToCategory2D
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.preprocessing import *
from sklearn.preprocessing._encoders import _BaseEncoder
from sklearn.utils import Tags

# a dataframe, e.g. of pandas: it has a length, and can be converted to an array
class _DataFrame:
    def __len__(self, /) -> int: ...
    def __array__(self, /) -> onp.Array2D[Any]: ...

# functions for `feature_name_combiner`: only the first two take the name of a feature and a category, and return a name
def _combine(feature: str, category: object) -> str: ...
def _combine_number(feature: str, category: int) -> str: ...
def _combine_to_int(feature: str, category: object) -> int: ...
def _combine_one(feature: str) -> str: ...

X: onp.Array2D[np.str_]
X_object: onp.Array2D[np.object_]
X_int: onp.Array2D[np.int64]
X_float: onp.Array2D[np.float64]
X_nd: onp.ArrayND[Any]
rows: list[list[str]]
mixed_rows: list[list[object]]
tuples: list[tuple[str, int]]
sequences: Sequence[Sequence[str]]
row_arrays: list[onp.Array1D[np.str_]]
df: _DataFrame
X_any: Any

# the encoded data
codes: onp.Array2D[np.float64]
code_rows: list[list[float]]
codes_csr: sp.csr_matrix[np.float64]
codes_coo_array: sp.coo_array[np.float64]

y: onp.Array1D[np.int64]
weights: onp.Array1D[np.float64]
names: list[str]
names_array: onp.Array1D[np.str_]
name: str
# the categories of each feature, and the category to drop of each feature
pets: onp.Array1D[np.str_]
sizes: list[str]
category_lists: list[list[str]]
dropped: list[str]
first_of_each: onp.Array1D[np.object_]
# how often each category of a feature occurs
pet_counts: onp.Array1D[np.int64]
size_counts: onp.Array1D[np.int64]
# the number of the category of each value, and which of the values are known categories
X_codes: onp.Array2D[np.intp]
X_known: onp.Array2D[np.bool]
flag: bool
np_flag: np.bool
np_int: np.int64
np_float: np.float32
settings: dict[str, Any]

# the encoded data, if it is sparse: a CSR matrix, or a CSR array with `sklearn.set_config(sparse_interface="sparray")`
type _CSR = sp.csr_matrix[Any] | sp.csr_array[Any]

# an encoder that gives sparse data, one that gives an array, and one that can be either
encoder: OneHotEncoder[_CSR]
dense: OneHotEncoder[onp.Array2D[Any]]
either: OneHotEncoder

###
# creating it: the encoded data is sparse, unless `sparse_output` is false

assert_type(OneHotEncoder(), OneHotEncoder[_CSR])
assert_type(OneHotEncoder(sparse_output=True), OneHotEncoder[_CSR])
assert_type(OneHotEncoder(sparse_output=False), OneHotEncoder[onp.Array2D[Any]])
assert_type(OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), OneHotEncoder[onp.Array2D[Any]])
assert_type(OneHotEncoder(drop="first", handle_unknown="ignore", min_frequency=2), OneHotEncoder[_CSR])
# a flag that is only known when the code runs: the encoded data can be either
assert_type(OneHotEncoder(sparse_output=flag), OneHotEncoder[Any])
assert_type(OneHotEncoder(sparse_output=np_flag), OneHotEncoder[Any])
assert_type(OneHotEncoder(sparse_output=flag, drop="if_binary", dtype=int), OneHotEncoder[Any])
# a flag without a type, and arguments from a `dict`
assert_type(OneHotEncoder(sparse_output=settings["sparse_output"]), OneHotEncoder[Any])
assert_type(OneHotEncoder(handle_unknown="ignore", sparse_output=settings["sparse_output"]), OneHotEncoder[Any])
assert_type(OneHotEncoder(**settings), OneHotEncoder[Any])

# the plain name stands for both kinds, but one kind is not the other
assert_type(either, OneHotEncoder[Any])
from_sparse: OneHotEncoder = encoder
from_dense: OneHotEncoder = dense
not_dense: OneHotEncoder[onp.Array2D[Any]] = encoder  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
not_sparse: OneHotEncoder[_CSR] = dense  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
# the type argument can be less exact than the encoded data: any array, or sparse data in any format
any_array: OneHotEncoder[onp.ArrayND[Any]] = dense
any_sparse: OneHotEncoder[Sparse] = encoder

assert_type(clone(encoder), OneHotEncoder[_CSR])
assert_type(clone(dense), OneHotEncoder[onp.Array2D[Any]])
assert_type(clone(either), OneHotEncoder[Any])

OneHotEncoder("auto")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(sparse_output=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(sparse_output=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(sparse_output="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the old name of `sparse_output`, which scikit-learn 1.4 removed
OneHotEncoder(sparse=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

# `categories`: a list that holds the categories of each feature
OneHotEncoder(categories="auto")
OneHotEncoder(categories=[["cat", "dog"], ["big", "small"]])
OneHotEncoder(categories=[["cat", "dog"], [1, 2, 3]])
OneHotEncoder(categories=[pets, sizes])
OneHotEncoder(categories=category_lists)

OneHotEncoder(categories="all")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(categories=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(categories=(["cat", "dog"], ["big", "small"]))  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(categories=X)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

# `drop`: one of two rules, or the category to drop of each feature
OneHotEncoder(drop=None)
OneHotEncoder(drop="first")
OneHotEncoder(drop="if_binary")
OneHotEncoder(drop=["cat", "big"])
OneHotEncoder(drop=("cat", 1))
OneHotEncoder(drop=["cat", 1])
OneHotEncoder(drop=dropped)
OneHotEncoder(drop=first_of_each)

OneHotEncoder(drop="last")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(drop=name)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(drop=0)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(drop={"cat", "big"})  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

# `dtype`: the dtype of the encoded data, which holds numbers
OneHotEncoder(dtype=np.float32)
OneHotEncoder(dtype=np.uint8)
OneHotEncoder(dtype=int)
OneHotEncoder(dtype=bool)
OneHotEncoder(dtype=np.bool)
OneHotEncoder(dtype="float32")
OneHotEncoder(dtype=X_int.dtype)
OneHotEncoder(dtype=X_known.dtype)

OneHotEncoder(dtype=object)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(dtype=np.str_)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(dtype=X.dtype)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(dtype=1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

# `handle_unknown`: what to do with a category that `fit` has not seen
OneHotEncoder(handle_unknown="error")
OneHotEncoder(handle_unknown="ignore")
OneHotEncoder(handle_unknown="infrequent_if_exist")
OneHotEncoder(handle_unknown="warn")

OneHotEncoder(handle_unknown="raise")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(handle_unknown=name)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(handle_unknown=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(handle_unknown=True)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

# `min_frequency` and `max_categories`: they put the rare categories of a feature into one group
OneHotEncoder(min_frequency=5)
OneHotEncoder(min_frequency=np_int)
OneHotEncoder(min_frequency=0.1)
OneHotEncoder(min_frequency=None)
OneHotEncoder(max_categories=3)
OneHotEncoder(max_categories=np_int)
OneHotEncoder(max_categories=None)

OneHotEncoder(min_frequency="rare")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(min_frequency=[5])  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# as a share of the samples it has to be a `float`: scikit-learn rejects a `np.float32`
OneHotEncoder(min_frequency=np_float)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(max_categories=0.5)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(max_categories="auto")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

# `feature_name_combiner`: `"concat"`, or a function that makes the name of a new feature
OneHotEncoder(feature_name_combiner="concat")
OneHotEncoder(feature_name_combiner=_combine)
# a category can be of any type, so a function that expects numbers is accepted as well
OneHotEncoder(feature_name_combiner=_combine_number)
OneHotEncoder(feature_name_combiner=lambda feature, category: f"{feature}={category}")

OneHotEncoder(feature_name_combiner="join")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(feature_name_combiner=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(feature_name_combiner=_combine_one)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
OneHotEncoder(feature_name_combiner=_combine_to_int)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

assert_type(encoder.categories, Literal["auto"] | list[Any])
assert_type(encoder.drop, Literal["first", "if_binary"] | ToCategory1D | None)
assert_type(encoder.sparse_output, Bool)
assert_type(encoder.dtype, type[complex | npc.number | np.bool] | np.dtype[npc.number | np.bool] | str)
assert_type(encoder.handle_unknown, Literal["error", "ignore", "infrequent_if_exist", "warn"])
assert_type(encoder.min_frequency, Int | float | None)
assert_type(encoder.max_categories, Int | None)
assert_type(encoder.feature_name_combiner, Literal["concat"] | Callable[[str, Any], str])

encoder_bases: tuple[_BaseEncoder, TransformerMixin, BaseEstimator] = (encoder, encoder, encoder)

###
# fitting it: the data has two dimensions, and holds text, numbers, or both

assert_type(encoder.fit(X), OneHotEncoder[_CSR])
assert_type(dense.fit(X), OneHotEncoder[onp.Array2D[Any]])
assert_type(either.fit(X), OneHotEncoder[Any])
assert_type(encoder.fit(X_object), OneHotEncoder[_CSR])
assert_type(encoder.fit(X_int), OneHotEncoder[_CSR])
assert_type(encoder.fit(X_float), OneHotEncoder[_CSR])
assert_type(encoder.fit(X_nd), OneHotEncoder[_CSR])
assert_type(encoder.fit(rows), OneHotEncoder[_CSR])
assert_type(encoder.fit(mixed_rows), OneHotEncoder[_CSR])
assert_type(encoder.fit(tuples), OneHotEncoder[_CSR])
assert_type(encoder.fit(sequences), OneHotEncoder[_CSR])
assert_type(encoder.fit(row_arrays), OneHotEncoder[_CSR])
assert_type(encoder.fit(df), OneHotEncoder[_CSR])
assert_type(encoder.fit(X_any), OneHotEncoder[_CSR])
assert_type(encoder.fit([["Male", 1], ["Female", 3], ["Female", 2]]), OneHotEncoder[_CSR])
assert_type(encoder.fit([["cat", None], ["dog", "big"]]), OneHotEncoder[_CSR])
assert_type(encoder.fit([[1, 2.5], [3, 4]]), OneHotEncoder[_CSR])
assert_type(encoder.fit((("cat", 1), ("dog", 2))), OneHotEncoder[_CSR])
# `y` is ignored
assert_type(encoder.fit(X, y), OneHotEncoder[_CSR])
assert_type(encoder.fit(X=X, y=None), OneHotEncoder[_CSR])
assert_type(encoder.fit(df, names), OneHotEncoder[_CSR])

encoder.fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
encoder.fit(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# one list of text has only one dimension: scikit-learn asks to reshape it
encoder.fit(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit(["cat", "dog", "cat"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit([1, 2, 3])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit("cat")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit(name)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit({"pet": ["cat", "dog"]})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# sparse data is not accepted
encoder.fit(codes_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit(codes_coo_array)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
encoder.fit(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

assert_type(encoder.categories_, list[onp.Array1D[Any]])
assert_type(encoder.drop_idx_, onp.Array1D[np.object_] | None)
assert_type(encoder.infrequent_categories_, list[onp.Array1D[Any] | None])
assert_type(encoder.n_features_in_, int)
assert_type(encoder.feature_names_in_, onp.Array1D[np.object_])

# a `LabelEncoder` has this attribute, a `OneHotEncoder` has `categories_`
encoder.classes_  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
encoder.infrequent_categories_ = []  # type: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]  # pyrefly: ignore[read-only]

###
# encoding data: the result is a sparse matrix or an array, as the encoder was created

assert_type(encoder.transform(X), _CSR)
assert_type(encoder.transform(X_object), _CSR)
assert_type(encoder.transform(X_int), _CSR)
assert_type(encoder.transform(rows), _CSR)
assert_type(encoder.transform(mixed_rows), _CSR)
assert_type(encoder.transform(sequences), _CSR)
assert_type(encoder.transform(df), _CSR)
assert_type(encoder.transform(X_any), _CSR)
assert_type(encoder.transform(X=X), _CSR)
assert_type(encoder.fit_transform(X), _CSR)
assert_type(encoder.fit_transform(rows), _CSR)
assert_type(encoder.fit_transform(sequences), _CSR)
assert_type(encoder.fit_transform(df), _CSR)
assert_type(encoder.fit_transform(X, y), _CSR)
assert_type(encoder.fit_transform(X=X, y=None), _CSR)
assert_type(encoder.fit_transform(df, names), _CSR)
assert_type(encoder.fit(X).transform(X), _CSR)
assert_type(OneHotEncoder().fit_transform(X), _CSR)

assert_type(dense.transform(X), onp.Array2D[Any])
assert_type(dense.transform(X_object), onp.Array2D[Any])
assert_type(dense.transform(X_int), onp.Array2D[Any])
assert_type(dense.transform(rows), onp.Array2D[Any])
assert_type(dense.transform(mixed_rows), onp.Array2D[Any])
assert_type(dense.transform(sequences), onp.Array2D[Any])
assert_type(dense.transform(df), onp.Array2D[Any])
assert_type(dense.transform(X_any), onp.Array2D[Any])
assert_type(dense.transform(X=X), onp.Array2D[Any])
assert_type(dense.fit_transform(X), onp.Array2D[Any])
assert_type(dense.fit_transform(rows), onp.Array2D[Any])
assert_type(dense.fit_transform(sequences), onp.Array2D[Any])
assert_type(dense.fit_transform(df), onp.Array2D[Any])
assert_type(dense.fit_transform(X, y), onp.Array2D[Any])
assert_type(dense.fit_transform(X=X, y=None), onp.Array2D[Any])
assert_type(dense.fit(X).transform(X), onp.Array2D[Any])
assert_type(OneHotEncoder(sparse_output=False).fit_transform(X), onp.Array2D[Any])

# with an encoder that can be either, the result is not known
assert_type(either.transform(X), Any)
assert_type(either.fit_transform(X), Any)
assert_type(OneHotEncoder(sparse_output=flag).fit_transform(X), Any)

# a sparse matrix can be made dense, an array is dense already
encoder.transform(X).toarray()
dense.transform(X).toarray()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
dense.fit_transform(X).toarray()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
# a sparse matrix is not an array, and neither result is a dataframe
np.hstack([X_float, encoder.transform(X)])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
encoder.transform(X).columns  # type: ignore[union-attr]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
dense.transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

encoder.transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
encoder.transform(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.transform("cat")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.transform(codes_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.transform(X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
dense.transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
dense.transform(codes_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit_transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
encoder.fit_transform(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit_transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit_transform("cat")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit_transform(codes_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.fit_transform(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
encoder.fit_transform(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
dense.fit_transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
dense.fit_transform(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

# after `set_output`, the encoded data can be a dataframe
assert_type(dense.set_output(transform="pandas").fit_transform(df), Any)
assert_type(dense.set_output(transform="default").fit_transform(df), onp.Array2D[Any])

###
# decoding it: this takes the encoded data, which holds numbers, and gives the categories back

assert_type(encoder.inverse_transform(codes), onp.Array2D[Any])
assert_type(encoder.inverse_transform(code_rows), onp.Array2D[Any])
assert_type(encoder.inverse_transform(codes_csr), onp.Array2D[Any])
assert_type(encoder.inverse_transform(codes_coo_array), onp.Array2D[Any])
assert_type(encoder.inverse_transform(X=codes), onp.Array2D[Any])
assert_type(encoder.inverse_transform(encoder.transform(X)), onp.Array2D[Any])
assert_type(dense.inverse_transform(dense.transform(X)), onp.Array2D[Any])
assert_type(either.inverse_transform(either.transform(X)), onp.Array2D[Any])

encoder.inverse_transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
encoder.inverse_transform(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform(X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform(rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# one row of encoded data has only one dimension
encoder.inverse_transform([0.0, 1.0, 1.0, 0.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.inverse_transform(codes, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
# a `StandardScaler` has this option, an encoder does not
encoder.inverse_transform(codes, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
encoder.inverse_transform(codes).toarray()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# the names of the new features

assert_type(encoder.get_feature_names_out(), onp.Array1D[np.object_])
assert_type(encoder.get_feature_names_out(None), onp.Array1D[np.object_])
assert_type(encoder.get_feature_names_out(names), onp.Array1D[np.object_])
assert_type(encoder.get_feature_names_out(("pet", "size")), onp.Array1D[np.object_])
assert_type(encoder.get_feature_names_out(names_array), onp.Array1D[np.object_])
assert_type(encoder.get_feature_names_out(encoder.feature_names_in_), onp.Array1D[np.object_])
assert_type(encoder.get_feature_names_out(input_features=np.array(["pet", "size"])), onp.Array1D[np.object_])
assert_type(dense.get_feature_names_out(), onp.Array1D[np.object_])

encoder.get_feature_names_out(0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.get_feature_names_out([0, 1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
encoder.get_feature_names_out(names, names)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
# the parameter is called `input_features`
encoder.get_feature_names_out(features=names)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# the old name of this method, which scikit-learn 1.2 removed
encoder.get_feature_names()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# its other methods

assert_type(encoder.__sklearn_tags__(), Tags)
assert_type(encoder.set_params(drop="first"), OneHotEncoder[_CSR])
assert_type(dense.set_params(drop="first"), OneHotEncoder[onp.Array2D[Any]])

# unlike a `StandardScaler`, it cannot be fitted in batches
encoder.partial_fit(X)  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# what a subclass can use and replace

# an encoder with other parameters, and with another way to encode
class _Similarity(OneHotEncoder):
    n_jobs: int | None

    def __init__(self, /, *, categories: Literal["auto"] | list[Any] = "auto", n_jobs: int | None = None) -> None: ...
    @override
    def fit(self, /, X: ToCategory2D, y: Any = None) -> Self: ...
    @override
    def transform(self, /, X: ToCategory2D, fast: bool = True) -> onp.Array2D[np.float64]: ...
    @override
    def fit_transform(self, /, X: ToCategory2D, y: Any = None, **fit_params: Any) -> onp.Array2D[np.float64]: ...

# this one replaces nothing
class _Plain(OneHotEncoder): ...

# another encoder with the same base class
class _Counts(_BaseEncoder):
    def fit(self, /, X: ToCategory2D, y: Any = None) -> Self: ...
    def transform(self, /, X: ToCategory2D) -> onp.Array2D[np.intp]: ...

similarity: _Similarity
plain: _Plain
counts: _Counts

assert_type(_Similarity(n_jobs=2), _Similarity)
assert_type(similarity.fit(X), _Similarity)
assert_type(similarity.n_jobs, int | None)
assert_type(similarity.transform(X, fast=False), onp.Array2D[np.float64])
assert_type(similarity.fit_transform(X), onp.Array2D[np.float64])
# the private helpers that such an encoder calls
assert_type(similarity._check_X(X), tuple[list[onp.Array1D[Any]], int, int])
assert_type(similarity._check_X(sequences, ensure_all_finite="allow-nan"), tuple[list[onp.Array1D[Any]], int, int])
assert_type(similarity._check_X(X, ensure_all_finite=flag), tuple[list[onp.Array1D[Any]], int, int])
assert_type(similarity._infrequent_enabled, bool)
assert_type(similarity._n_features_outs, list[int])
assert_type(similarity._compute_n_features_outs(), list[int])
assert_type(similarity._compute_transformed_categories(0), onp.Array1D[Any])
assert_type(similarity._compute_transformed_categories(0, remove_dropped=flag), onp.Array1D[Any])
assert_type(similarity._remove_dropped_categories(pets, 0), onp.Array1D[Any])
assert_type(similarity._map_drop_idx_to_infrequent(0, 1), Int)
assert_type(similarity._map_drop_idx_to_infrequent(0, np_int), Int)
assert_type(similarity._drop_idx_after_grouping, onp.Array1D[np.object_] | None)
assert_type(similarity._check_get_feature_name_combiner(), Callable[[str, Any], str])
assert_type(similarity._set_drop_idx(), None)
assert_type(similarity._check_infrequent_enabled(), None)

similarity._check_X(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
similarity._compute_transformed_categories("pet")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# a subclass does not say which kind of encoder it is, so the results that it inherits are not known
assert_type(_Plain(sparse_output=False), _Plain)
assert_type(plain.fit(X), _Plain)
assert_type(plain.transform(X), Any)
assert_type(plain.fit_transform(X), Any)
assert_type(plain.inverse_transform(plain.transform(X)), onp.Array2D[Any])

assert_type(counts.fit(X), _Counts)
assert_type(counts.transform(X), onp.Array2D[np.intp])
assert_type(counts.fit_transform(X), Any)
assert_type(counts.categories_, list[onp.Array1D[Any]])
assert_type(counts.infrequent_categories_, list[onp.Array1D[Any] | None])
assert_type(counts.__sklearn_tags__(), Tags)
assert_type(counts._fit(X), dict[str, Any])
assert_type(counts._fit(sequences, handle_unknown="ignore", ensure_all_finite="allow-nan", return_counts=True), dict[str, Any])
assert_type(
    counts._fit(X, ensure_all_finite=flag, return_counts=flag, return_and_ignore_missing_for_infrequent=flag), dict[str, Any]
)
assert_type(counts._transform(X), tuple[onp.Array2D[np.intp], onp.Array2D[np.bool]])
assert_type(
    counts._transform(
        sequences, handle_unknown="ignore", ensure_all_finite="allow-nan", warn_on_unknown=True, ignore_category_indices={0: 1}
    ),
    tuple[onp.Array2D[np.intp], onp.Array2D[np.bool]],
)
assert_type(
    counts._transform(X, ensure_all_finite=flag, warn_on_unknown=flag, ignore_category_indices=None),
    tuple[onp.Array2D[np.intp], onp.Array2D[np.bool]],
)
assert_type(counts._infrequent_indices, list[onp.Array1D[np.intp] | None])
assert_type(counts._default_to_infrequent_mappings, list[onp.Array1D[np.int64] | None])
assert_type(counts._identify_infrequent(pet_counts, 4, 0), onp.Array1D[np.intp] | None)
assert_type(counts._fit_infrequent_category_mapping(4, [pet_counts, size_counts], {}), None)
assert_type(counts._fit_infrequent_category_mapping(4, (pet_counts, size_counts), {0: 1}), None)
assert_type(counts._map_infrequent_categories(X_codes, X_known, None), None)
assert_type(counts._map_infrequent_categories(X_codes, X_known, {0: 1}), None)

counts._identify_infrequent(sizes, 4, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
counts._fit_infrequent_category_mapping(4, pet_counts, {})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
counts._map_infrequent_categories(X, X_known, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

counts._fit(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
counts._transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# a `_BaseEncoder` has no parameters of its own
counts.drop_idx_  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
counts.sparse_output  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# the names that aren't stubbed yet are `Any`

assert_type(sklearn.preprocessing._encoders.does_not_exist, Any)
