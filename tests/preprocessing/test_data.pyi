from typing import Any, Self, assert_type, override

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

import sklearn.preprocessing._data
from sklearn._typing import Bool, Sparse
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin, clone
from sklearn.callback import CallbackSupportMixin
from sklearn.preprocessing import *
from sklearn.utils import Tags
from sklearn.utils.metadata_routing import MetadataRouter

# a dataframe, e.g. of pandas: it has a length, and can be converted to an array
class _DataFrame:
    def __len__(self, /) -> int: ...
    def __array__(self, /) -> onp.Array2D[Any]: ...

X: onp.Array2D[np.float64]
X_int: onp.Array2D[np.int64]
X_nd: onp.ArrayND[np.float32]
rows: list[list[float]]
df: _DataFrame
X_any: Any

X_csr: sp.csr_matrix[np.float32]
X_csc: sp.csc_matrix[np.float64]
X_csr_array: sp.csr_array[np.float64]
X_coo_array: sp.coo_array[np.int64]
X_sparse: Sparse
X_mixed: onp.Array2D[np.float64] | sp.csr_matrix[np.float64]

y: onp.Array1D[np.int64]
weights: onp.Array1D[np.float64]
names: list[str]
name: str
flag: bool
np_flag: np.bool

scaler: StandardScaler

###
# creating a scaler

assert_type(StandardScaler(), StandardScaler)
assert_type(StandardScaler(copy=False, with_mean=False, with_std=False), StandardScaler)
assert_type(StandardScaler(copy=flag, with_mean=flag, with_std=flag), StandardScaler)
assert_type(StandardScaler(copy=np_flag, with_mean=np_flag, with_std=np_flag), StandardScaler)
assert_type(clone(scaler), StandardScaler)

StandardScaler(False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
StandardScaler(copy=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
StandardScaler(copy=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
StandardScaler(copy="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
StandardScaler(with_mean=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
StandardScaler(with_mean=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
StandardScaler(with_mean="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
StandardScaler(with_std=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
StandardScaler(with_std=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
StandardScaler(with_std="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
StandardScaler(with_scale=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

assert_type(scaler.copy, Bool)
assert_type(scaler.with_mean, Bool)
assert_type(scaler.with_std, Bool)

callback_support: CallbackSupportMixin = scaler
one_to_one: OneToOneFeatureMixin = scaler
transformer: TransformerMixin = scaler
estimator: BaseEstimator = scaler

###
# fitting it

assert_type(scaler.fit(X), StandardScaler)
assert_type(scaler.fit(X_nd), StandardScaler)
assert_type(scaler.fit(X_int, y, weights), StandardScaler)
assert_type(scaler.fit(rows, None, [0.5, 1]), StandardScaler)
assert_type(scaler.fit(X=df, y=names, sample_weight=None, metadata=1), StandardScaler)
assert_type(scaler.fit(X_csr), StandardScaler)
assert_type(scaler.fit(X_coo_array), StandardScaler)
assert_type(scaler.fit(X_mixed), StandardScaler)
assert_type(scaler.partial_fit(X), StandardScaler)
assert_type(scaler.partial_fit(X_nd), StandardScaler)
assert_type(scaler.partial_fit(X_int, y, weights), StandardScaler)
assert_type(scaler.partial_fit(rows, None, [0.5, 1]), StandardScaler)
assert_type(scaler.partial_fit(X=df, y=names, sample_weight=None, metadata=1), StandardScaler)
assert_type(scaler.partial_fit(X_csr), StandardScaler)
assert_type(scaler.partial_fit(X_coo_array), StandardScaler)
assert_type(scaler.partial_fit(X_mixed), StandardScaler)

scaler.fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
scaler.fit(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler.fit([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler.fit(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler.fit(X, y, "balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler.fit(X, y, weights, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
scaler.partial_fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
scaler.partial_fit(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler.partial_fit([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler.partial_fit(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler.partial_fit(X, y, "balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler.partial_fit(X, y, weights, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

assert_type(scaler.mean_, onp.Array1D[np.float64] | Any)
assert_type(scaler.var_, onp.Array1D[np.float64] | Any)
assert_type(scaler.scale_, onp.Array1D[np.float64] | Any)
assert_type(scaler.n_samples_seen_, np.float64 | Any)
assert_type(scaler.n_features_in_, int)
assert_type(scaler.feature_names_in_, onp.Array1D[np.object_])

scaler.mean  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
scaler.std_  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# scaling data, and scaling it back

assert_type(scaler.transform(X), onp.Array2D[Any])
assert_type(scaler.transform(X_nd), onp.Array2D[Any])
assert_type(scaler.transform(X_int, False), onp.Array2D[Any])
assert_type(scaler.transform(rows, None), onp.Array2D[Any])
assert_type(scaler.transform(X=df, copy=flag), onp.Array2D[Any])
assert_type(scaler.transform(X_csr), sp.csr_matrix[Any])
assert_type(scaler.transform(X_csc, None), sp.csr_matrix[Any])
assert_type(scaler.transform(X=X_csr, copy=flag), sp.csr_matrix[Any])
assert_type(scaler.transform(X_csr_array), sp.csr_array[Any])
assert_type(scaler.transform(X_coo_array, None), sp.csr_array[Any])
assert_type(scaler.transform(X=X_csr_array, copy=flag), sp.csr_array[Any])
assert_type(scaler.transform(X_sparse), sp.csr_matrix[Any] | sp.csr_array[Any])
assert_type(scaler.transform(X_mixed), onp.Array2D[Any] | sp.csr_matrix[Any])

scaler.transform()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
scaler.transform(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.transform(X, y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.transform(X, copy="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.transform(X_csr, copy="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.transform(X_csr_array, copy="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.transform(X, with_mean=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
scaler.transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

assert_type(scaler.inverse_transform(X), onp.Array2D[Any])
assert_type(scaler.inverse_transform(X_nd), onp.Array2D[Any])
assert_type(scaler.inverse_transform(X_int, False), onp.Array2D[Any])
assert_type(scaler.inverse_transform(rows, None), onp.Array2D[Any])
assert_type(scaler.inverse_transform(X=df, copy=flag), onp.Array2D[Any])
assert_type(scaler.inverse_transform(X_csr), sp.csr_matrix[Any])
assert_type(scaler.inverse_transform(X_csc, None), sp.csr_matrix[Any])
assert_type(scaler.inverse_transform(X=X_csr, copy=flag), sp.csr_matrix[Any])
assert_type(scaler.inverse_transform(X_csr_array), sp.csr_array[Any])
assert_type(scaler.inverse_transform(X_coo_array, None), sp.csr_array[Any])
assert_type(scaler.inverse_transform(X=X_csr_array, copy=flag), sp.csr_array[Any])
assert_type(scaler.inverse_transform(X_sparse), sp.csr_matrix[Any] | sp.csr_array[Any])
assert_type(scaler.inverse_transform(X_mixed), onp.Array2D[Any] | sp.csr_matrix[Any])

scaler.inverse_transform()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
scaler.inverse_transform(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.inverse_transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.inverse_transform(X, y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.inverse_transform(X, copy="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.inverse_transform(X_csr, copy="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.inverse_transform(X_csr_array, copy="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.inverse_transform(X, with_mean=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
scaler.inverse_transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

assert_type(scaler.fit_transform(X), onp.Array2D[Any])
assert_type(scaler.fit_transform(X_nd), onp.Array2D[Any])
assert_type(scaler.fit_transform(X_int, y, sample_weight=weights), onp.Array2D[Any])
assert_type(scaler.fit_transform(rows, None, sample_weight=[0.5, 1]), onp.Array2D[Any])
assert_type(scaler.fit_transform(X=df, y=names, sample_weight=None, metadata=1), onp.Array2D[Any])
assert_type(scaler.fit_transform(X_csr), sp.csr_matrix[Any])
assert_type(scaler.fit_transform(X_csc, y, sample_weight=weights), sp.csr_matrix[Any])
assert_type(scaler.fit_transform(X_csc, None, sample_weight=[0.5, 1]), sp.csr_matrix[Any])
assert_type(scaler.fit_transform(X=X_csr, y=names, sample_weight=None, metadata=1), sp.csr_matrix[Any])
assert_type(scaler.fit_transform(X_csr_array), sp.csr_array[Any])
assert_type(scaler.fit_transform(X_coo_array, y, sample_weight=weights), sp.csr_array[Any])
assert_type(scaler.fit_transform(X_coo_array, None, sample_weight=[0.5, 1]), sp.csr_array[Any])
assert_type(scaler.fit_transform(X=X_csr_array, y=names, sample_weight=None, metadata=1), sp.csr_array[Any])
assert_type(scaler.fit_transform(X_sparse), sp.csr_matrix[Any] | sp.csr_array[Any])
assert_type(scaler.fit_transform(X_mixed), onp.Array2D[Any] | sp.csr_matrix[Any])

scaler.fit_transform()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
scaler.fit_transform(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.fit_transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.fit_transform(X, y, weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
scaler.fit_transform(X_csr, y, weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
scaler.fit_transform(X_csr_array, y, weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
scaler.fit_transform(X, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.fit_transform(X_csr, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.fit_transform(X_csr_array, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
scaler.fit_transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

# the result can replace the data
X_scaled: onp.Array2D[np.float64] = scaler.fit_transform(X)
X_csr_scaled: sp.csr_matrix[np.float32] = scaler.fit_transform(X_csr)
X_csr_array_scaled: sp.csr_array[np.float64] = scaler.fit_transform(X_csr_array)

# after this, the result is a dataframe
assert_type(scaler.set_output(transform="pandas").fit_transform(df).columns, Any)
assert_type(scaler.set_output(transform="default").fit_transform(df), onp.Array2D[Any])

###
# its other methods

assert_type(scaler.get_metadata_routing(), MetadataRouter)
assert_type(scaler.__sklearn_tags__(), Tags)
assert_type(scaler.set_fit_request(), StandardScaler)
assert_type(scaler.set_fit_request(sample_weight=flag), StandardScaler)
assert_type(scaler.set_fit_request(sample_weight=name), StandardScaler)
assert_type(scaler.set_fit_request(sample_weight=None), StandardScaler)
assert_type(scaler.set_partial_fit_request(), StandardScaler)
assert_type(scaler.set_partial_fit_request(sample_weight=flag), StandardScaler)
assert_type(scaler.set_partial_fit_request(sample_weight=name), StandardScaler)
assert_type(scaler.set_partial_fit_request(sample_weight=None), StandardScaler)
assert_type(scaler.set_transform_request(), StandardScaler)
assert_type(scaler.set_transform_request(copy=flag), StandardScaler)
assert_type(scaler.set_transform_request(copy=name), StandardScaler)
assert_type(scaler.set_transform_request(copy=None), StandardScaler)
assert_type(scaler.set_inverse_transform_request(), StandardScaler)
assert_type(scaler.set_inverse_transform_request(copy=flag), StandardScaler)
assert_type(scaler.set_inverse_transform_request(copy=name), StandardScaler)
assert_type(scaler.set_inverse_transform_request(copy=None), StandardScaler)

scaler.set_fit_request(True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
scaler.set_fit_request(sample_weight=1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler.set_fit_request(copy=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
scaler.set_partial_fit_request(True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
scaler.set_partial_fit_request(sample_weight=1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler.set_partial_fit_request(copy=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
scaler.set_transform_request(True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
scaler.set_transform_request(copy=1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler.set_transform_request(sample_weight=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
scaler.set_inverse_transform_request(True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
scaler.set_inverse_transform_request(copy=1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler.set_inverse_transform_request(sample_weight=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# what a subclass can use and replace

class _Clipped(StandardScaler):
    _parameter_constraints: dict[str, Any] = ...

    clip: float | None

    def __init__(self, /, *, clip: float | None = None, with_mean: bool = True, with_std: bool = True) -> None: ...
    @override
    def fit(self, /, X: Any, y: object = None, sample_weight: Any = None, **params: Any) -> Self: ...
    @override
    def transform(self, /, X: Any, copy: bool | None = None) -> Any: ...

# this one replaces nothing
class _Named(StandardScaler): ...

clipped: _Clipped
named: _Named

assert_type(clipped.fit(X), _Clipped)
assert_type(clipped.transform(X), Any)
assert_type(named.fit(X), _Named)
assert_type(named.partial_fit(X), _Named)
assert_type(named._partial_fit(X, y, weights, "fit"), _Named)
assert_type(named.set_fit_request(sample_weight=True), _Named)
assert_type(named.set_partial_fit_request(sample_weight=True), _Named)
assert_type(named.set_transform_request(copy=True), _Named)
assert_type(named.set_inverse_transform_request(copy=True), _Named)

assert_type(StandardScaler._parameter_constraints, dict[str, Any])
assert_type(scaler._reset(), None)
assert_type(scaler._partial_fit(X_nd, y, weights, "fit"), StandardScaler)
assert_type(scaler._partial_fit(rows, None, None, "partial_fit"), StandardScaler)
assert_type(scaler._partial_fit(X_sparse, names, [0.5, 1], routing_method="fit", metadata=1), StandardScaler)

scaler._partial_fit(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
scaler._partial_fit(X, y, weights, "transform")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler._partial_fit(None, y, weights, "fit")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler._partial_fit([0.5, 1.5], y, weights, "fit")  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler._partial_fit(names, y, weights, "fit")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scaler._partial_fit(X, y, "balanced", "fit")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the names that aren't stubbed yet are `Any`

assert_type(sklearn.preprocessing.does_not_exist, Any)
assert_type(sklearn.preprocessing._data.does_not_exist, Any)
