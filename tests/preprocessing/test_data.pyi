from typing import Any, Literal, Self, assert_type, override

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

import sklearn.preprocessing._data
from sklearn._typing import Bool, Float, Sparse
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
X_csc_array: sp.csc_array[np.float32]
X_coo_array: sp.coo_array[np.int64]
X_sparse: Sparse
X_mixed: onp.Array2D[np.float64] | sp.csr_matrix[np.float64]

y: onp.Array1D[np.int64]
weights: onp.Array1D[np.float64]
column: onp.Array1D[np.float32]
names: list[str]
name: str
flag: bool
np_flag: np.bool
np_int: np.int64
np_float: np.float32
limits: tuple[float, float]

scaler: StandardScaler
min_max: MinMaxScaler
robust: RobustScaler
max_abs: MaxAbsScaler
power: PowerTransformer

###
# `StandardScaler`: creating it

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
# `MinMaxScaler`: creating it

assert_type(MinMaxScaler(), MinMaxScaler)
assert_type(MinMaxScaler((-1, 0.5)), MinMaxScaler)
assert_type(MinMaxScaler((-1, np_int), copy=False, clip=True), MinMaxScaler)
assert_type(MinMaxScaler((-1, np_float), copy=flag, clip=flag), MinMaxScaler)
assert_type(MinMaxScaler(feature_range=(np_int, 2.5), copy=np_flag, clip=np_flag), MinMaxScaler)
assert_type(MinMaxScaler(feature_range=(np_float, 2.5)), MinMaxScaler)
assert_type(MinMaxScaler(limits), MinMaxScaler)
assert_type(clone(min_max), MinMaxScaler)

MinMaxScaler(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler([0, 1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler((0,))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler((0, 1, 2))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler((None, 1))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler((0, None))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler(("low", 1))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler((0, "high"))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler((0, 1), False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
MinMaxScaler(copy=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler(copy=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler(copy="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler(clip=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler(clip=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler(clip="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinMaxScaler(with_mean=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

assert_type(min_max.feature_range, tuple[Float, Float])
assert_type(min_max.copy, Bool)
assert_type(min_max.clip, Bool)

min_max_bases: tuple[OneToOneFeatureMixin, TransformerMixin, BaseEstimator] = (min_max, min_max, min_max)

###
# fitting it

assert_type(min_max.fit(X), MinMaxScaler)
assert_type(min_max.fit(X_nd), MinMaxScaler)
assert_type(min_max.fit(X_int, y), MinMaxScaler)
assert_type(min_max.fit(rows, None), MinMaxScaler)
assert_type(min_max.fit(X=df, y=names), MinMaxScaler)
assert_type(min_max.partial_fit(X), MinMaxScaler)
assert_type(min_max.partial_fit(X_nd), MinMaxScaler)
assert_type(min_max.partial_fit(X_int, y), MinMaxScaler)
assert_type(min_max.partial_fit(rows, None), MinMaxScaler)
assert_type(min_max.partial_fit(X=df, y=names), MinMaxScaler)

min_max.fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
min_max.fit(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.fit([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.fit(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.fit(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.fit(X_csr_array)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.fit(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
min_max.fit(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
min_max.partial_fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
min_max.partial_fit(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.partial_fit([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.partial_fit(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.partial_fit(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.partial_fit(X_csr_array)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.partial_fit(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
min_max.partial_fit(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

assert_type(min_max.min_, onp.Array1D[Any])
assert_type(min_max.scale_, onp.Array1D[Any])
assert_type(min_max.data_min_, onp.Array1D[Any])
assert_type(min_max.data_max_, onp.Array1D[Any])
assert_type(min_max.data_range_, onp.Array1D[Any])
assert_type(min_max.n_samples_seen_, int)
assert_type(min_max.n_features_in_, int)
assert_type(min_max.feature_names_in_, onp.Array1D[np.object_])

min_max.min  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
min_max.mean_  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# scaling data, and scaling it back

assert_type(min_max.transform(X), onp.Array2D[Any])
assert_type(min_max.transform(X_nd), onp.Array2D[Any])
assert_type(min_max.transform(X_int), onp.Array2D[Any])
assert_type(min_max.transform(rows), onp.Array2D[Any])
assert_type(min_max.transform(X=df), onp.Array2D[Any])

min_max.transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
min_max.transform(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.transform(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.transform(X_csr_array)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.transform(X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
min_max.transform(X, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
min_max.transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

assert_type(min_max.inverse_transform(X), onp.Array2D[Any])
assert_type(min_max.inverse_transform(X_nd), onp.Array2D[Any])
assert_type(min_max.inverse_transform(X_int), onp.Array2D[Any])
assert_type(min_max.inverse_transform(rows), onp.Array2D[Any])
assert_type(min_max.inverse_transform(X=df), onp.Array2D[Any])

min_max.inverse_transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
min_max.inverse_transform(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.inverse_transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.inverse_transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.inverse_transform(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.inverse_transform(X_csr_array)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.inverse_transform(X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
min_max.inverse_transform(X, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
min_max.inverse_transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

assert_type(min_max.fit_transform(X), onp.Array2D[Any])
assert_type(min_max.fit_transform(X_nd), onp.Array2D[Any])
assert_type(min_max.fit_transform(X_int, y), onp.Array2D[Any])
assert_type(min_max.fit_transform(rows, None), onp.Array2D[Any])
assert_type(min_max.fit_transform(X=df, y=names), onp.Array2D[Any])

min_max.fit_transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
min_max.fit_transform(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.fit_transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.fit_transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.fit_transform(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.fit_transform(X_csr_array)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_max.fit_transform(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
min_max.fit_transform(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
min_max.fit_transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

assert_type(min_max.set_output(transform="pandas").fit_transform(df).columns, Any)
assert_type(min_max.set_output(transform="default").fit_transform(df), onp.Array2D[Any])

###
# its other methods

assert_type(min_max.__sklearn_tags__(), Tags)

# unlike a `StandardScaler`, it does not support callbacks
min_max.set_callbacks()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# what a subclass can use and replace

class _Symmetric(MinMaxScaler):
    _parameter_constraints: dict[str, Any] = ...

    margin: float

    def __init__(self, /, feature_range: tuple[float, float] = (-1, 1), *, margin: float = 0) -> None: ...
    @override
    def fit(self, /, X: Any, y: object = None) -> Self: ...
    @override
    def transform(self, /, X: Any) -> Any: ...
    @override
    def fit_transform(self, /, X: Any, y: object = None, **fit_params: Any) -> Any: ...

# this one replaces nothing
class _Plain(MinMaxScaler): ...

symmetric: _Symmetric
plain: _Plain

assert_type(symmetric.fit(X), _Symmetric)
assert_type(symmetric.transform(X), Any)
assert_type(plain.fit(X), _Plain)
assert_type(plain.partial_fit(X), _Plain)

assert_type(MinMaxScaler._parameter_constraints, dict[str, Any])
assert_type(min_max._reset(), None)

###
# `RobustScaler`: creating it

assert_type(RobustScaler(), RobustScaler)
assert_type(RobustScaler(with_centering=False, with_scaling=False, copy=False, unit_variance=True), RobustScaler)
assert_type(RobustScaler(with_centering=flag, with_scaling=flag, copy=flag, unit_variance=flag), RobustScaler)
assert_type(RobustScaler(with_centering=np_flag, with_scaling=np_flag, copy=np_flag, unit_variance=np_flag), RobustScaler)
assert_type(RobustScaler(quantile_range=(10, 90.5)), RobustScaler)
assert_type(RobustScaler(quantile_range=(2.5, 97)), RobustScaler)
assert_type(RobustScaler(quantile_range=(np_float, np_int)), RobustScaler)
assert_type(RobustScaler(quantile_range=(np_int, 99.5)), RobustScaler)
assert_type(RobustScaler(quantile_range=(0, np_float)), RobustScaler)
assert_type(RobustScaler(quantile_range=limits), RobustScaler)
assert_type(clone(robust), RobustScaler)

RobustScaler(False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
RobustScaler(with_centering=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(with_centering=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(with_centering="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(with_scaling=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(with_scaling=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(with_scaling="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(copy=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(copy=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(copy="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(unit_variance=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(unit_variance=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(unit_variance="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(quantile_range=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(quantile_range=50)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(quantile_range=[25, 75])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(quantile_range=(25,))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(quantile_range=(25, 50, 75))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(quantile_range=(None, 75))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(quantile_range=(25, None))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(quantile_range=("low", 75))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(quantile_range=(25, "high"))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RobustScaler(with_mean=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

assert_type(robust.with_centering, Bool)
assert_type(robust.with_scaling, Bool)
assert_type(robust.quantile_range, tuple[Float, Float])
assert_type(robust.unit_variance, Bool)
assert_type(robust.copy, Bool)

robust_bases: tuple[OneToOneFeatureMixin, TransformerMixin, BaseEstimator] = (robust, robust, robust)

###
# fitting it

assert_type(robust.fit(X), RobustScaler)
assert_type(robust.fit(X_nd), RobustScaler)
assert_type(robust.fit(X_int, y), RobustScaler)
assert_type(robust.fit(rows, None), RobustScaler)
assert_type(robust.fit(X=df, y=names), RobustScaler)
assert_type(robust.fit(X_csc), RobustScaler)
assert_type(robust.fit(X_csc_array, y), RobustScaler)
assert_type(robust.fit(X_sparse), RobustScaler)
assert_type(robust.fit(X_mixed), RobustScaler)

robust.fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
robust.fit(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
robust.fit([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
robust.fit(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
robust.fit([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
robust.fit(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
robust.fit(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
robust.partial_fit(X)  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

assert_type(robust.center_, onp.Array1D[Any] | Any)
assert_type(robust.scale_, onp.Array1D[np.float64] | Any)
assert_type(robust.n_features_in_, int)
assert_type(robust.feature_names_in_, onp.Array1D[np.object_])

robust.center  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
robust.mean_  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
robust.n_samples_seen_  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# scaling data, and scaling it back: the CSC format is kept, and the other formats become CSR

assert_type(robust.transform(X), onp.Array2D[Any])
assert_type(robust.transform(X_nd), onp.Array2D[Any])
assert_type(robust.transform(X_int), onp.Array2D[Any])
assert_type(robust.transform(rows), onp.Array2D[Any])
assert_type(robust.transform(X=df), onp.Array2D[Any])
assert_type(robust.transform(X_csr), sp.csr_matrix[Any])
assert_type(robust.transform(X=X_csr), sp.csr_matrix[Any])
assert_type(robust.transform(X_csc), sp.csc_matrix[Any])
assert_type(robust.transform(X=X_csc), sp.csc_matrix[Any])
assert_type(robust.transform(X_coo_array), sp.csr_array[Any])
assert_type(robust.transform(X=X_csr_array), sp.csr_array[Any])
assert_type(robust.transform(X_csc_array), sp.csc_array[Any])
assert_type(robust.transform(X=X_csc_array), sp.csc_array[Any])
assert_type(robust.transform(X_sparse), sp.csr_matrix[Any] | sp.csr_array[Any])
assert_type(robust.transform(X_mixed), onp.Array2D[Any] | sp.csr_matrix[Any])

robust.transform()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.transform(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
robust.transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
robust.transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
robust.transform([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
robust.transform(X, y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.transform(X, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.transform(X_csr, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.transform(X_csc, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.transform(X_csr_array, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.transform(X_csc_array, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

assert_type(robust.inverse_transform(X), onp.Array2D[Any])
assert_type(robust.inverse_transform(X_nd), onp.Array2D[Any])
assert_type(robust.inverse_transform(X_int), onp.Array2D[Any])
assert_type(robust.inverse_transform(rows), onp.Array2D[Any])
assert_type(robust.inverse_transform(X=df), onp.Array2D[Any])
assert_type(robust.inverse_transform(X_csr), sp.csr_matrix[Any])
assert_type(robust.inverse_transform(X=X_csr), sp.csr_matrix[Any])
assert_type(robust.inverse_transform(X_csc), sp.csc_matrix[Any])
assert_type(robust.inverse_transform(X=X_csc), sp.csc_matrix[Any])
assert_type(robust.inverse_transform(X_coo_array), sp.csr_array[Any])
assert_type(robust.inverse_transform(X=X_csr_array), sp.csr_array[Any])
assert_type(robust.inverse_transform(X_csc_array), sp.csc_array[Any])
assert_type(robust.inverse_transform(X=X_csc_array), sp.csc_array[Any])
assert_type(robust.inverse_transform(X_sparse), sp.csr_matrix[Any] | sp.csr_array[Any])
assert_type(robust.inverse_transform(X_mixed), onp.Array2D[Any] | sp.csr_matrix[Any])

robust.inverse_transform()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.inverse_transform(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
robust.inverse_transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
robust.inverse_transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
robust.inverse_transform([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
robust.inverse_transform(X, y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.inverse_transform(X, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.inverse_transform(X_csr, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.inverse_transform(X_csc, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.inverse_transform(X_csr_array, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.inverse_transform(X_csc_array, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.inverse_transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

assert_type(robust.fit_transform(X), onp.Array2D[Any])
assert_type(robust.fit_transform(X_nd), onp.Array2D[Any])
assert_type(robust.fit_transform(X_int, y), onp.Array2D[Any])
assert_type(robust.fit_transform(rows, None), onp.Array2D[Any])
assert_type(robust.fit_transform(X=df, y=names), onp.Array2D[Any])
assert_type(robust.fit_transform(X_csr), sp.csr_matrix[Any])
assert_type(robust.fit_transform(X=X_csr, y=names), sp.csr_matrix[Any])
assert_type(robust.fit_transform(X_csc), sp.csc_matrix[Any])
assert_type(robust.fit_transform(X_csc, y), sp.csc_matrix[Any])
assert_type(robust.fit_transform(X=X_csc, y=names), sp.csc_matrix[Any])
assert_type(robust.fit_transform(X_coo_array), sp.csr_array[Any])
assert_type(robust.fit_transform(X=X_csr_array, y=names), sp.csr_array[Any])
assert_type(robust.fit_transform(X_csc_array), sp.csc_array[Any])
assert_type(robust.fit_transform(X_csc_array, y), sp.csc_array[Any])
assert_type(robust.fit_transform(X=X_csc_array, y=names), sp.csc_array[Any])
assert_type(robust.fit_transform(X_sparse, y), sp.csr_matrix[Any] | sp.csr_array[Any])
assert_type(robust.fit_transform(X_mixed, y), onp.Array2D[Any] | sp.csr_matrix[Any])

robust.fit_transform()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.fit_transform(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
robust.fit_transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
robust.fit_transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
robust.fit_transform([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
robust.fit_transform(X, y, weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.fit_transform(X, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.fit_transform(X_csr, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.fit_transform(X_csc, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.fit_transform(X_csr_array, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.fit_transform(X_csc_array, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
robust.fit_transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

# the result can replace the data
X_csc_scaled: sp.csc_matrix[np.float64] = robust.fit_transform(X_csc)
X_csc_array_scaled: sp.csc_array[np.float32] = robust.fit_transform(X_csc_array)

assert_type(robust.set_output(transform="pandas").fit_transform(df).columns, Any)
assert_type(robust.set_output(transform="default").fit_transform(df), onp.Array2D[Any])

###
# its other methods

assert_type(robust.__sklearn_tags__(), Tags)

# like a `MinMaxScaler`, it does not support callbacks
robust.set_callbacks()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# what a subclass can use and replace

class _Limited(RobustScaler):
    _parameter_constraints: dict[str, Any] = ...

    limit: float

    def __init__(self, /, *, quantile_range: tuple[float, float] = (5, 95), limit: float = 3) -> None: ...
    @override
    def fit(self, /, X: Any, y: object = None) -> Self: ...
    @override
    def transform(self, /, X: Any) -> Any: ...
    @override
    def fit_transform(self, /, X: Any, y: object = None, **fit_params: Any) -> Any: ...

# this one replaces nothing
class _Unchanged(RobustScaler): ...

limited: _Limited
unchanged: _Unchanged

assert_type(limited.fit(X), _Limited)
assert_type(limited.transform(X), Any)
assert_type(unchanged.fit(X), _Unchanged)
assert_type(unchanged.fit_transform(X_csc), sp.csc_matrix[Any])

assert_type(RobustScaler._parameter_constraints, dict[str, Any])

###
# `MaxAbsScaler`: creating it

assert_type(MaxAbsScaler(), MaxAbsScaler)
assert_type(MaxAbsScaler(copy=False, clip=True), MaxAbsScaler)
assert_type(MaxAbsScaler(copy=flag, clip=flag), MaxAbsScaler)
assert_type(MaxAbsScaler(copy=np_flag, clip=np_flag), MaxAbsScaler)
assert_type(clone(max_abs), MaxAbsScaler)

MaxAbsScaler(False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
MaxAbsScaler(copy=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MaxAbsScaler(copy=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MaxAbsScaler(copy="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MaxAbsScaler(clip=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MaxAbsScaler(clip=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MaxAbsScaler(clip="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MaxAbsScaler(feature_range=(0, 1))  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

assert_type(max_abs.copy, Bool)
assert_type(max_abs.clip, Bool)

max_abs_bases: tuple[OneToOneFeatureMixin, TransformerMixin, BaseEstimator] = (max_abs, max_abs, max_abs)

###
# fitting it

assert_type(max_abs.fit(X), MaxAbsScaler)
assert_type(max_abs.fit(X_nd), MaxAbsScaler)
assert_type(max_abs.fit(X_int, y), MaxAbsScaler)
assert_type(max_abs.fit(rows, None), MaxAbsScaler)
assert_type(max_abs.fit(X=df, y=names), MaxAbsScaler)
assert_type(max_abs.fit(X_csc), MaxAbsScaler)
assert_type(max_abs.fit(X_csc_array, y), MaxAbsScaler)
assert_type(max_abs.fit(X_sparse), MaxAbsScaler)
assert_type(max_abs.fit(X_mixed), MaxAbsScaler)
assert_type(max_abs.partial_fit(X), MaxAbsScaler)
assert_type(max_abs.partial_fit(X_nd), MaxAbsScaler)
assert_type(max_abs.partial_fit(X_int, y), MaxAbsScaler)
assert_type(max_abs.partial_fit(rows, None), MaxAbsScaler)
assert_type(max_abs.partial_fit(X=df, y=names), MaxAbsScaler)
assert_type(max_abs.partial_fit(X_csc), MaxAbsScaler)
assert_type(max_abs.partial_fit(X_csc_array, y), MaxAbsScaler)
assert_type(max_abs.partial_fit(X_sparse), MaxAbsScaler)
assert_type(max_abs.partial_fit(X_mixed), MaxAbsScaler)

max_abs.fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
max_abs.fit(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
max_abs.fit([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
max_abs.fit(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
max_abs.fit([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
max_abs.fit(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
max_abs.fit(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
max_abs.partial_fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
max_abs.partial_fit(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
max_abs.partial_fit([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
max_abs.partial_fit(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
max_abs.partial_fit([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
max_abs.partial_fit(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
max_abs.partial_fit(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

assert_type(max_abs.scale_, onp.Array1D[Any])
assert_type(max_abs.max_abs_, onp.Array1D[Any])
assert_type(max_abs.n_samples_seen_, int)
assert_type(max_abs.n_features_in_, int)
assert_type(max_abs.feature_names_in_, onp.Array1D[np.object_])

max_abs.max_abs  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
max_abs.data_max_  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
max_abs.center_  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# scaling data, and scaling it back: like a `RobustScaler`, it keeps the CSC format

assert_type(max_abs.transform(X), onp.Array2D[Any])
assert_type(max_abs.transform(X_nd), onp.Array2D[Any])
assert_type(max_abs.transform(X_int), onp.Array2D[Any])
assert_type(max_abs.transform(rows), onp.Array2D[Any])
assert_type(max_abs.transform(X=df), onp.Array2D[Any])
assert_type(max_abs.transform(X_csr), sp.csr_matrix[Any])
assert_type(max_abs.transform(X=X_csr), sp.csr_matrix[Any])
assert_type(max_abs.transform(X_csc), sp.csc_matrix[Any])
assert_type(max_abs.transform(X=X_csc), sp.csc_matrix[Any])
assert_type(max_abs.transform(X_coo_array), sp.csr_array[Any])
assert_type(max_abs.transform(X=X_csr_array), sp.csr_array[Any])
assert_type(max_abs.transform(X_csc_array), sp.csc_array[Any])
assert_type(max_abs.transform(X=X_csc_array), sp.csc_array[Any])
assert_type(max_abs.transform(X_sparse), sp.csr_matrix[Any] | sp.csr_array[Any])
assert_type(max_abs.transform(X_mixed), onp.Array2D[Any] | sp.csr_matrix[Any])

max_abs.transform()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.transform(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
max_abs.transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
max_abs.transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
max_abs.transform([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
max_abs.transform(X, y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.transform(X, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.transform(X_csr, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.transform(X_csc, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.transform(X_csr_array, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.transform(X_csc_array, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

assert_type(max_abs.inverse_transform(X), onp.Array2D[Any])
assert_type(max_abs.inverse_transform(X_nd), onp.Array2D[Any])
assert_type(max_abs.inverse_transform(X_int), onp.Array2D[Any])
assert_type(max_abs.inverse_transform(rows), onp.Array2D[Any])
assert_type(max_abs.inverse_transform(X=df), onp.Array2D[Any])
assert_type(max_abs.inverse_transform(X_csr), sp.csr_matrix[Any])
assert_type(max_abs.inverse_transform(X=X_csr), sp.csr_matrix[Any])
assert_type(max_abs.inverse_transform(X_csc), sp.csc_matrix[Any])
assert_type(max_abs.inverse_transform(X=X_csc), sp.csc_matrix[Any])
assert_type(max_abs.inverse_transform(X_coo_array), sp.csr_array[Any])
assert_type(max_abs.inverse_transform(X=X_csr_array), sp.csr_array[Any])
assert_type(max_abs.inverse_transform(X_csc_array), sp.csc_array[Any])
assert_type(max_abs.inverse_transform(X=X_csc_array), sp.csc_array[Any])
assert_type(max_abs.inverse_transform(X_sparse), sp.csr_matrix[Any] | sp.csr_array[Any])
assert_type(max_abs.inverse_transform(X_mixed), onp.Array2D[Any] | sp.csr_matrix[Any])

max_abs.inverse_transform()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.inverse_transform(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
max_abs.inverse_transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
max_abs.inverse_transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
max_abs.inverse_transform([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
max_abs.inverse_transform(X, y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.inverse_transform(X, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.inverse_transform(X_csr, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.inverse_transform(X_csc, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.inverse_transform(X_csr_array, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.inverse_transform(X_csc_array, copy=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.inverse_transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

assert_type(max_abs.fit_transform(X), onp.Array2D[Any])
assert_type(max_abs.fit_transform(X_nd), onp.Array2D[Any])
assert_type(max_abs.fit_transform(X_int, y), onp.Array2D[Any])
assert_type(max_abs.fit_transform(rows, None), onp.Array2D[Any])
assert_type(max_abs.fit_transform(X=df, y=names), onp.Array2D[Any])
assert_type(max_abs.fit_transform(X_csr), sp.csr_matrix[Any])
assert_type(max_abs.fit_transform(X=X_csr, y=names), sp.csr_matrix[Any])
assert_type(max_abs.fit_transform(X_csc), sp.csc_matrix[Any])
assert_type(max_abs.fit_transform(X_csc, y), sp.csc_matrix[Any])
assert_type(max_abs.fit_transform(X=X_csc, y=names), sp.csc_matrix[Any])
assert_type(max_abs.fit_transform(X_coo_array), sp.csr_array[Any])
assert_type(max_abs.fit_transform(X=X_csr_array, y=names), sp.csr_array[Any])
assert_type(max_abs.fit_transform(X_csc_array), sp.csc_array[Any])
assert_type(max_abs.fit_transform(X_csc_array, y), sp.csc_array[Any])
assert_type(max_abs.fit_transform(X=X_csc_array, y=names), sp.csc_array[Any])
assert_type(max_abs.fit_transform(X_sparse, y), sp.csr_matrix[Any] | sp.csr_array[Any])
assert_type(max_abs.fit_transform(X_mixed, y), onp.Array2D[Any] | sp.csr_matrix[Any])

max_abs.fit_transform()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.fit_transform(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
max_abs.fit_transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
max_abs.fit_transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
max_abs.fit_transform([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
max_abs.fit_transform(X, y, weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.fit_transform(X, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.fit_transform(X_csr, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.fit_transform(X_csc, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.fit_transform(X_csr_array, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.fit_transform(X_csc_array, sample_weight=weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
max_abs.fit_transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

assert_type(max_abs.set_output(transform="pandas").fit_transform(df).columns, Any)
assert_type(max_abs.set_output(transform="default").fit_transform(df), onp.Array2D[Any])

###
# its other methods

assert_type(max_abs.__sklearn_tags__(), Tags)

# like a `MinMaxScaler`, it does not support callbacks
max_abs.set_callbacks()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# what a subclass can use and replace

class _Shrunk(MaxAbsScaler):
    _parameter_constraints: dict[str, Any] = ...

    factor: float

    def __init__(self, /, *, clip: bool = False, factor: float = 0.5) -> None: ...
    @override
    def fit(self, /, X: Any, y: object = None) -> Self: ...
    @override
    def transform(self, /, X: Any) -> Any: ...
    @override
    def fit_transform(self, /, X: Any, y: object = None, **fit_params: Any) -> Any: ...

# this one replaces nothing
class _Same(MaxAbsScaler): ...

shrunk: _Shrunk
same: _Same

assert_type(shrunk.fit(X), _Shrunk)
assert_type(shrunk.transform(X), Any)
assert_type(same.fit(X), _Same)
assert_type(same.partial_fit(X), _Same)
assert_type(same.fit_transform(X_csc), sp.csc_matrix[Any])

assert_type(MaxAbsScaler._parameter_constraints, dict[str, Any])
assert_type(max_abs._reset(), None)

###
# `PowerTransformer`: creating it

assert_type(PowerTransformer(), PowerTransformer)
assert_type(PowerTransformer("box-cox"), PowerTransformer)
assert_type(PowerTransformer("yeo-johnson", standardize=False, copy=False), PowerTransformer)
assert_type(PowerTransformer(method="box-cox", standardize=flag, copy=flag), PowerTransformer)
assert_type(PowerTransformer(method="yeo-johnson", standardize=np_flag, copy=np_flag), PowerTransformer)
assert_type(clone(power), PowerTransformer)

PowerTransformer("boxcox")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PowerTransformer("Box-Cox")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PowerTransformer(method="log")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PowerTransformer(method=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PowerTransformer(method=name)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PowerTransformer(True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PowerTransformer("box-cox", False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
PowerTransformer(standardize=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PowerTransformer(standardize=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PowerTransformer(standardize="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PowerTransformer(copy=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PowerTransformer(copy=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PowerTransformer(copy="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PowerTransformer(with_mean=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

assert_type(power.method, Literal["yeo-johnson", "box-cox"])
assert_type(power.standardize, Bool)
assert_type(power.copy, Bool)

power_bases: tuple[OneToOneFeatureMixin, TransformerMixin, BaseEstimator] = (power, power, power)

###
# fitting it

assert_type(power.fit(X), PowerTransformer)
assert_type(power.fit(X_nd), PowerTransformer)
assert_type(power.fit(X_int, y), PowerTransformer)
assert_type(power.fit(rows, None), PowerTransformer)
assert_type(power.fit(X=df, y=names), PowerTransformer)

power.fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
power.fit(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.fit([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.fit(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.fit([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.fit(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.fit(X_csr_array)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.fit(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
power.fit(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# not reported: an array with one dimension. The stubs count the dimensions of a list, but not the ones of an array.
assert_type(power.fit(weights), PowerTransformer)

assert_type(power.lambdas_, onp.Array1D[Any])
assert_type(power.n_features_in_, int)
assert_type(power.feature_names_in_, onp.Array1D[np.object_])

power.lambdas  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
power.scale_  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# transforming data, and transforming it back

assert_type(power.transform(X), onp.Array2D[Any])
assert_type(power.transform(X_nd), onp.Array2D[Any])
assert_type(power.transform(X_int), onp.Array2D[Any])
assert_type(power.transform(rows), onp.Array2D[Any])
assert_type(power.transform(X=df), onp.Array2D[Any])

power.transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
power.transform(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.transform([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.transform(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.transform(X_csr_array)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.transform(X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
power.transform(X, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
power.transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
# not reported: an array with one dimension
assert_type(power.transform(weights), onp.Array2D[Any])

assert_type(power.inverse_transform(X), onp.Array2D[Any])
assert_type(power.inverse_transform(X_nd), onp.Array2D[Any])
assert_type(power.inverse_transform(X_int), onp.Array2D[Any])
assert_type(power.inverse_transform(rows), onp.Array2D[Any])
assert_type(power.inverse_transform(X=df), onp.Array2D[Any])

power.inverse_transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
power.inverse_transform(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.inverse_transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.inverse_transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.inverse_transform([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.inverse_transform(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.inverse_transform(X_csr_array)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.inverse_transform(X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
power.inverse_transform(X, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
power.inverse_transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
# not reported: an array with one dimension
assert_type(power.inverse_transform(weights), onp.Array2D[Any])

assert_type(power.fit_transform(X), onp.Array2D[Any])
assert_type(power.fit_transform(X_nd), onp.Array2D[Any])
assert_type(power.fit_transform(X_int, y), onp.Array2D[Any])
assert_type(power.fit_transform(rows, None), onp.Array2D[Any])
assert_type(power.fit_transform(X=df, y=names), onp.Array2D[Any])

power.fit_transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
power.fit_transform(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.fit_transform([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.fit_transform(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.fit_transform([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.fit_transform(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.fit_transform(X_csr_array)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power.fit_transform(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
power.fit_transform(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
power.fit_transform(df).columns  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
# not reported: an array with one dimension
assert_type(power.fit_transform(weights), onp.Array2D[Any])

# the result can replace the data, also if the data is not `float64`
X_power: onp.Array2D[np.float64] = power.fit_transform(X)
X_nd_power: onp.ArrayND[np.float32] = power.fit_transform(X_nd)

# after this, the result is a dataframe
assert_type(power.set_output(transform="pandas").fit_transform(df).columns, Any)
assert_type(power.set_output(transform="default").fit_transform(df), onp.Array2D[Any])

###
# its other methods

assert_type(power.__sklearn_tags__(), Tags)

# like a `MinMaxScaler`, it does not support callbacks
power.set_callbacks()  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
# and it cannot learn in steps
power.partial_fit(X)  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# what a subclass can use and replace

class _Safe(PowerTransformer):
    _parameter_constraints: dict[str, Any] = ...

    relative: bool

    def __init__(
        self, /, method: Literal["yeo-johnson", "box-cox"] = "yeo-johnson", *, standardize: bool = True, relative: bool = False
    ) -> None: ...
    @override
    def _fit(self, /, X: Any, y: object = None, force_transform: bool = False) -> onp.ArrayND[Any]: ...
    @override
    def transform(self, /, X: Any) -> onp.ArrayND[Any]: ...
    # the helpers for one feature can work with a `float`
    @override
    def _yeo_johnson_optimize(self, /, x: onp.ArrayND[Any]) -> float: ...
    @override
    def _yeo_johnson_inverse_transform(self, /, x: onp.ArrayND[Any], lmbda: float) -> onp.ArrayND[Any]: ...

# this one replaces nothing
class _Basic(PowerTransformer): ...

safe: _Safe
basic: _Basic

assert_type(safe.fit(X), _Safe)
assert_type(safe.transform(X), onp.ArrayND[Any])
assert_type(safe._yeo_johnson_optimize(weights), float)
assert_type(basic.fit(X), _Basic)
assert_type(basic.fit_transform(X), onp.Array2D[Any])

assert_type(PowerTransformer._parameter_constraints, dict[str, Any])
assert_type(power._scaler, StandardScaler)

assert_type(power._fit(X), onp.Array2D[Any])
assert_type(power._fit(X_nd, y), onp.Array2D[Any])
assert_type(power._fit(rows, None, True), onp.Array2D[Any])
assert_type(power._fit(X=df, y=names, force_transform=flag), onp.Array2D[Any])

power._fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
power._fit(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._fit([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._fit(names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._fit([[1j, 2.5], [0.5, 1j]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._fit(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._fit(X, y, "yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# not reported: an array with one dimension
assert_type(power._fit(weights), onp.Array2D[Any])

assert_type(power._check_input(X, True), onp.Array2D[Any])
assert_type(power._check_input(X_nd, in_fit=False), onp.Array2D[Any])
assert_type(power._check_input(rows, False, True, True), onp.Array2D[Any])
assert_type(power._check_input(X=df, in_fit=flag, check_positive=flag, check_shape=flag), onp.Array2D[Any])

power._check_input(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
power._check_input(None, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._check_input([0.5, 1.5], True)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._check_input(names, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._check_input([[1j, 2.5], [0.5, 1j]], True)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._check_input(X_csr, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._check_input(X, "yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._check_input(X, True, "yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._check_input(X, True, False, "yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# not reported: an array with one dimension
assert_type(power._check_input(weights, True), onp.Array2D[Any])

# the helpers for one feature: `x` is a column of the data, and `lmbda` is its value in `lambdas_`
assert_type(power._box_cox_optimize(weights), float)
assert_type(power._box_cox_optimize(x=column), float)
assert_type(power._yeo_johnson_optimize(weights), float)
assert_type(power._yeo_johnson_optimize(x=column), float)
assert_type(power._yeo_johnson_inverse_transform(weights, 0.5), onp.Array1D[np.float64])
assert_type(power._yeo_johnson_inverse_transform(column, 2), onp.Array1D[np.float32])
assert_type(power._yeo_johnson_inverse_transform(x=weights, lmbda=np.float64(0.5)), onp.Array1D[np.float64])

power._box_cox_optimize()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
power._box_cox_optimize([0.5, 1.5])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._box_cox_optimize(y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._box_cox_optimize(X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._yeo_johnson_optimize()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
power._yeo_johnson_optimize([0.5, 1.5])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._yeo_johnson_optimize(y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._yeo_johnson_optimize(X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._yeo_johnson_inverse_transform(weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
power._yeo_johnson_inverse_transform([0.5, 1.5], 0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._yeo_johnson_inverse_transform(y, 0.5)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
power._yeo_johnson_inverse_transform(X, 0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._yeo_johnson_inverse_transform(weights, "0.5")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
power._yeo_johnson_inverse_transform(weights, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# a `np.float32` is no `float`, so it is rejected, although it runs
power._yeo_johnson_inverse_transform(column, np_float)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the names that aren't stubbed yet are `Any`

assert_type(sklearn.preprocessing.does_not_exist, Any)
assert_type(sklearn.preprocessing._data.does_not_exist, Any)
