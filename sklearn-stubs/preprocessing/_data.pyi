from _typeshed import Incomplete
from typing import Any, Literal, Self, overload, override

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

from sklearn._typing import Bool, Sparse
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.callback import CallbackSupportMixin
from sklearn.utils._tags import Tags

__all__ = ["StandardScaler"]

# NOTE: The scaled data is an array, or a CSR matrix if the data is sparse. For a dataframe it is an array as well, unless
# `set_output` is used. The dtype is annotated as `Any`, because the scaled data often replaces the data: with the exact dtype,
# `X = scaler.fit_transform(X)` would be reported if `X` is e.g. an array of integers.
class StandardScaler(CallbackSupportMixin, OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    _parameter_constraints: dict[str, Any] = ...

    copy: Bool
    with_mean: Bool
    with_std: Bool

    # NOTE: These are `None` if they are not needed: `var_` and `scale_` with `with_std=False`, and `mean_` if `with_mean=False`
    # is used as well. `n_samples_seen_` is an array if there are missing values.
    mean_: onp.Array1D[np.float64] | Any
    var_: onp.Array1D[np.float64] | Any
    scale_: onp.Array1D[np.float64] | Any
    n_samples_seen_: np.float64 | Any
    n_features_in_: int
    feature_names_in_: onp.Array1D[np.object_]

    def __init__(self, /, *, copy: Bool = True, with_mean: Bool = True, with_std: Bool = True) -> None: ...

    #
    def _reset(self, /) -> None: ...
    def fit(
        self, /, X: onp.ToFloat2D | Sparse, y: Any = None, sample_weight: onp.ToFloat1D | None = None, **params: Any
    ) -> Self: ...
    def partial_fit(
        self, /, X: onp.ToFloat2D | Sparse, y: Any = None, sample_weight: onp.ToFloat1D | None = None, **params: Any
    ) -> Self: ...
    def _partial_fit(
        self,
        /,
        X: onp.ToFloat2D | Sparse,
        y: Any,
        sample_weight: onp.ToFloat1D | None,
        routing_method: Literal["fit", "partial_fit"],
        **params: Any,
    ) -> Self: ...

    #
    @overload
    def transform(self, /, X: onp.ToFloat2D, copy: bool | None = None) -> onp.Array2D[Any]: ...
    @overload
    def transform(self, /, X: sp.spmatrix, copy: bool | None = None) -> sp.csr_matrix[Any]: ...
    @overload
    def transform(self, /, X: sp.sparray, copy: bool | None = None) -> sp.csr_array[Any]: ...

    #
    @overload
    def inverse_transform(self, /, X: onp.ToFloat2D, copy: bool | None = None) -> onp.Array2D[Any]: ...
    @overload
    def inverse_transform(self, /, X: sp.spmatrix, copy: bool | None = None) -> sp.csr_matrix[Any]: ...
    @overload
    def inverse_transform(self, /, X: sp.sparray, copy: bool | None = None) -> sp.csr_array[Any]: ...

    # NOTE: This method is inherited at runtime. It passes the `sample_weight` and the other metadata on to `fit`.
    @override
    @overload
    def fit_transform(
        self, /, X: onp.ToFloat2D, y: Any = None, *, sample_weight: onp.ToFloat1D | None = None, **fit_params: Any
    ) -> onp.Array2D[Any]: ...
    @overload
    def fit_transform(
        self, /, X: sp.spmatrix, y: Any = None, *, sample_weight: onp.ToFloat1D | None = None, **fit_params: Any
    ) -> sp.csr_matrix[Any]: ...
    @overload
    def fit_transform(
        self, /, X: sp.sparray, y: Any = None, *, sample_weight: onp.ToFloat1D | None = None, **fit_params: Any
    ) -> sp.csr_array[Any]: ...

    #
    @override
    def __sklearn_tags__(self, /) -> Tags: ...

    # NOTE: These methods are generated at runtime, from the metadata that the methods above accept.
    @override
    def set_fit_request(self, /, *, sample_weight: bool | str | None = "$UNCHANGED$") -> Self: ...
    @override
    def set_partial_fit_request(self, /, *, sample_weight: bool | str | None = "$UNCHANGED$") -> Self: ...
    @override
    def set_transform_request(self, /, *, copy: bool | str | None = "$UNCHANGED$") -> Self: ...
    @override
    def set_inverse_transform_request(self, /, *, copy: bool | str | None = "$UNCHANGED$") -> Self: ...

# Marks this stub as incomplete, so that the names that aren't stubbed yet (e.g. `MinMaxScaler`) resolve to `Any`.
# TODO: remove this once all of `sklearn.preprocessing._data` is stubbed
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
