from _typeshed import Incomplete
from typing import Any, Literal, Self, overload, override

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Bool, Float, Sparse
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.callback import CallbackSupportMixin
from sklearn.utils._tags import Tags

__all__ = ["MaxAbsScaler", "MinMaxScaler", "PowerTransformer", "RobustScaler", "StandardScaler"]

# NOTE: Sparse data in the CSC format stays in this format, and every other format becomes CSR. The comment of the `RobustScaler`
# below explains the order of the overloads. The dtype of the scaled data is annotated as `Any`, for the same reason as for the
# `StandardScaler` below.
class MaxAbsScaler(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    _parameter_constraints: dict[str, Any] = ...

    copy: Bool
    clip: Bool

    # NOTE: The dtype of these arrays follows the data: `float32` data gives `float32`, and integers give `float64`.
    scale_: onp.Array1D[Any]
    max_abs_: onp.Array1D[Any]
    n_samples_seen_: int
    n_features_in_: int
    feature_names_in_: onp.Array1D[np.object_]

    def __init__(self, /, *, copy: Bool = True, clip: Bool = False) -> None: ...

    #
    def _reset(self, /) -> None: ...
    def fit(self, /, X: onp.ToFloat2D | Sparse, y: Any = None) -> Self: ...
    def partial_fit(self, /, X: onp.ToFloat2D | Sparse, y: Any = None) -> Self: ...

    #
    @overload
    def transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[Any]: ...
    @overload
    def transform(self, /, X: sp.csc_matrix[Any]) -> sp.csc_matrix[Any]: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def transform(self, /, X: sp.csc_array[Any]) -> sp.csc_array[Any]: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def transform(self, /, X: sp.spmatrix) -> sp.csr_matrix[Any]: ...
    @overload
    def transform(self, /, X: sp.sparray) -> sp.csr_array[Any]: ...

    #
    @overload
    def inverse_transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[Any]: ...
    @overload
    def inverse_transform(self, /, X: sp.csc_matrix[Any]) -> sp.csc_matrix[Any]: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def inverse_transform(self, /, X: sp.csc_array[Any]) -> sp.csc_array[Any]: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def inverse_transform(self, /, X: sp.spmatrix) -> sp.csr_matrix[Any]: ...
    @overload
    def inverse_transform(self, /, X: sp.sparray) -> sp.csr_array[Any]: ...

    # NOTE: This method is inherited at runtime. Its `**fit_params` are left out, because `fit` does not accept any.
    @override
    @overload
    def fit_transform(self, /, X: onp.ToFloat2D, y: Any = None) -> onp.Array2D[Any]: ...
    @overload
    def fit_transform(self, /, X: sp.csc_matrix[Any], y: Any = None) -> sp.csc_matrix[Any]: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def fit_transform(self, /, X: sp.csc_array[Any], y: Any = None) -> sp.csc_array[Any]: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def fit_transform(self, /, X: sp.spmatrix, y: Any = None) -> sp.csr_matrix[Any]: ...
    @overload
    def fit_transform(self, /, X: sp.sparray, y: Any = None) -> sp.csr_array[Any]: ...

    #
    @override
    def __sklearn_tags__(self, /) -> Tags: ...

# NOTE: Unlike the `StandardScaler` below, this scaler does not accept sparse data. The dtype of the scaled data is annotated
# as `Any`, for the same reason as there.
class MinMaxScaler(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    _parameter_constraints: dict[str, Any] = ...

    feature_range: tuple[Float, Float]
    copy: Bool
    clip: Bool

    # NOTE: The dtype of these arrays follows the data: `float32` data gives `float32`, and integers give `float64`.
    min_: onp.Array1D[Any]
    scale_: onp.Array1D[Any]
    data_min_: onp.Array1D[Any]
    data_max_: onp.Array1D[Any]
    data_range_: onp.Array1D[Any]
    n_samples_seen_: int
    n_features_in_: int
    feature_names_in_: onp.Array1D[np.object_]

    def __init__(self, /, feature_range: tuple[Float, Float] = (0, 1), *, copy: Bool = True, clip: Bool = False) -> None: ...

    #
    def _reset(self, /) -> None: ...
    def fit(self, /, X: onp.ToFloat2D, y: Any = None) -> Self: ...
    def partial_fit(self, /, X: onp.ToFloat2D, y: Any = None) -> Self: ...

    #
    def transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[Any]: ...
    def inverse_transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[Any]: ...

    # NOTE: This method is inherited at runtime. Its `**fit_params` are left out, because `fit` does not accept any.
    @override
    def fit_transform(self, /, X: onp.ToFloat2D, y: Any = None) -> onp.Array2D[Any]: ...

    #
    @override
    def __sklearn_tags__(self, /) -> Tags: ...

# NOTE: Like the `MinMaxScaler` above, this transformer does not accept sparse data. The dtype of the transformed data is
# annotated as `Any`, for the same reason as for the `StandardScaler` below.
class PowerTransformer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    _parameter_constraints: dict[str, Any] = ...

    method: Literal["yeo-johnson", "box-cox"]
    standardize: Bool
    copy: Bool

    # NOTE: This array has one value for each feature. Its dtype follows the data: `float32` data gives `float32`, and
    # integers give `float64`.
    lambdas_: onp.Array1D[Any]
    n_features_in_: int
    feature_names_in_: onp.Array1D[np.object_]

    # NOTE: This scaler only exists with `standardize=True`.
    _scaler: StandardScaler

    def __init__(
        self, /, method: Literal["yeo-johnson", "box-cox"] = "yeo-johnson", *, standardize: Bool = True, copy: Bool = True
    ) -> None: ...

    #
    def fit(self, /, X: onp.ToFloat2D, y: Any = None) -> Self: ...
    @override
    def fit_transform(self, /, X: onp.ToFloat2D, y: Any = None) -> onp.Array2D[Any]: ...
    def _fit(self, /, X: onp.ToFloat2D, y: Any = None, force_transform: bool = False) -> onp.Array2D[Any]: ...

    #
    def transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[Any]: ...
    def inverse_transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[Any]: ...

    # NOTE: These three helpers work on one feature: `x` is a column of the data, and `lmbda` is its value in `lambdas_`.
    # `lmbda` and the results of the two `_optimize` helpers are annotated as `float`, so that a subclass can replace the
    # helpers with methods that use `float`. At runtime they are numpy numbers, mostly a `np.float64`.
    def _yeo_johnson_inverse_transform[FloatingT: npc.floating](
        self, /, x: onp.Array1D[FloatingT], lmbda: float
    ) -> onp.Array1D[FloatingT]: ...
    def _box_cox_optimize(self, /, x: onp.Array1D[npc.floating]) -> float: ...
    def _yeo_johnson_optimize(self, /, x: onp.Array1D[npc.floating]) -> float: ...

    #
    def _check_input(
        self, /, X: onp.ToFloat2D, in_fit: bool, check_positive: bool = False, check_shape: bool = False
    ) -> onp.Array2D[Any]: ...

    #
    @override
    def __sklearn_tags__(self, /) -> Tags: ...

# NOTE: Sparse data in the CSC format stays in this format, and every other format becomes CSR. A CSC matrix is an `spmatrix` as
# well, so its overloads have to come first, and overlap with the ones for the other formats. The dtype of the scaled data is
# annotated as `Any`, for the same reason as for the `StandardScaler` below.
class RobustScaler(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    _parameter_constraints: dict[str, Any] = ...

    with_centering: Bool
    with_scaling: Bool
    quantile_range: tuple[Float, Float]
    unit_variance: Bool
    copy: Bool

    # NOTE: These are `None` if they are not needed: `center_` with `with_centering=False`, and `scale_` with
    # `with_scaling=False`. The dtype of `center_` follows the data.
    center_: onp.Array1D[Any] | Any
    scale_: onp.Array1D[np.float64] | Any
    n_features_in_: int
    feature_names_in_: onp.Array1D[np.object_]

    def __init__(
        self,
        /,
        *,
        with_centering: Bool = True,
        with_scaling: Bool = True,
        quantile_range: tuple[Float, Float] = (25.0, 75.0),
        copy: Bool = True,
        unit_variance: Bool = False,
    ) -> None: ...

    #
    def fit(self, /, X: onp.ToFloat2D | Sparse, y: Any = None) -> Self: ...

    #
    @overload
    def transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[Any]: ...
    @overload
    def transform(self, /, X: sp.csc_matrix[Any]) -> sp.csc_matrix[Any]: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def transform(self, /, X: sp.csc_array[Any]) -> sp.csc_array[Any]: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def transform(self, /, X: sp.spmatrix) -> sp.csr_matrix[Any]: ...
    @overload
    def transform(self, /, X: sp.sparray) -> sp.csr_array[Any]: ...

    #
    @overload
    def inverse_transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[Any]: ...
    @overload
    def inverse_transform(self, /, X: sp.csc_matrix[Any]) -> sp.csc_matrix[Any]: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def inverse_transform(self, /, X: sp.csc_array[Any]) -> sp.csc_array[Any]: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def inverse_transform(self, /, X: sp.spmatrix) -> sp.csr_matrix[Any]: ...
    @overload
    def inverse_transform(self, /, X: sp.sparray) -> sp.csr_array[Any]: ...

    # NOTE: This method is inherited at runtime. Its `**fit_params` are left out, because `fit` does not accept any.
    @override
    @overload
    def fit_transform(self, /, X: onp.ToFloat2D, y: Any = None) -> onp.Array2D[Any]: ...
    @overload
    def fit_transform(self, /, X: sp.csc_matrix[Any], y: Any = None) -> sp.csc_matrix[Any]: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def fit_transform(self, /, X: sp.csc_array[Any], y: Any = None) -> sp.csc_array[Any]: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def fit_transform(self, /, X: sp.spmatrix, y: Any = None) -> sp.csr_matrix[Any]: ...
    @overload
    def fit_transform(self, /, X: sp.sparray, y: Any = None) -> sp.csr_array[Any]: ...

    #
    @override
    def __sklearn_tags__(self, /) -> Tags: ...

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

# Marks this stub as incomplete, so that the names that aren't stubbed yet (e.g. `Normalizer`) resolve to `Any`.
# TODO: remove this once all of `sklearn.preprocessing._data` is stubbed
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
