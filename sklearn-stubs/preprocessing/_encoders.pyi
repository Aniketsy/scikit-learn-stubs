from collections.abc import Callable, Sequence
from typing import Any, Generic, Literal, Never, Self, overload, override
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Bool, Int, Sparse, ToCategory1D, ToCategory2D, ToStr1D
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils._tags import Tags

__all__ = ["OneHotEncoder", "OrdinalEncoder"]

# `number type`: the dtype of the encoded data
type _ToDType = type[complex | npc.number | np.bool] | np.dtype[npc.number | np.bool] | str
type _HandleUnknown = Literal["error", "ignore", "infrequent_if_exist", "warn"]
# `callable`: it is called with the name of a feature and with one of its categories, and returns the name of a new feature
type _FeatureNameCombiner = Callable[[str, Any], str]

# The encoded data, if it is sparse: a CSR matrix, or a CSR array with `sklearn.set_config(sparse_interface="sparray")`
type _CSR = sp.csr_matrix[Any] | sp.csr_array[Any]

# The type of the encoded data: sparse data or an array
# NOTE: This is written as a `TypeVar`, because the short form `class OneHotEncoder[T = Any]` needs Python 3.13.
_EncodedT_co = TypeVar("_EncodedT_co", covariant=True, default=Any)

class _BaseEncoder(TransformerMixin, BaseEstimator):
    # NOTE: This list has one array for each feature, with the categories that `fit` found in it.
    # The dtype of an array is `Any`, because it depends on the data: text or numbers.
    categories_: list[onp.Array1D[Any]]
    n_features_in_: int
    feature_names_in_: onp.Array1D[np.object_]

    # NOTE: The two lists below only exist if `_infrequent_enabled` is true.
    _infrequent_enabled: bool
    _infrequent_indices: list[onp.Array1D[np.intp] | None]
    _default_to_infrequent_mappings: list[onp.Array1D[np.int64] | None]

    def _check_X(
        self, /, X: ToCategory2D, ensure_all_finite: bool | Literal["allow-nan"] = True
    ) -> tuple[list[onp.Array1D[Any]], int, int]: ...
    def _fit(
        self,
        /,
        X: ToCategory2D,
        handle_unknown: str = "error",
        ensure_all_finite: bool | Literal["allow-nan"] = True,
        return_counts: bool = False,
        return_and_ignore_missing_for_infrequent: bool = False,
    ) -> dict[str, Any]: ...
    def _transform(
        self,
        /,
        X: ToCategory2D,
        handle_unknown: str = "error",
        ensure_all_finite: bool | Literal["allow-nan"] = True,
        warn_on_unknown: bool = False,
        ignore_category_indices: dict[int, int] | None = None,
    ) -> tuple[onp.Array2D[np.intp], onp.Array2D[np.bool]]: ...

    # NOTE: Reading this fails with an `AttributeError`, unless `min_frequency` or `max_categories` is set.
    @property
    def infrequent_categories_(self, /) -> list[onp.Array1D[Any] | None]: ...
    def _check_infrequent_enabled(self, /) -> None: ...
    def _identify_infrequent(
        self, /, category_count: onp.Array1D[npc.integer], n_samples: int, col_idx: int
    ) -> onp.Array1D[np.intp] | None: ...
    def _fit_infrequent_category_mapping(
        self, /, n_samples: int, category_counts: Sequence[onp.Array1D[npc.integer]], missing_indices: dict[int, int]
    ) -> None: ...
    def _map_infrequent_categories(
        self, /, X_int: onp.Array2D[npc.integer], X_mask: onp.Array2D[np.bool], ignore_category_indices: dict[int, int] | None
    ) -> None: ...

    #
    @override
    def __sklearn_tags__(self, /) -> Tags: ...

# NOTE: `transform` returns sparse data by default, and an array with `sparse_output=False`. To tell the two apart, this
# class has a type parameter in the stub: the type of the encoded data. The overloads of `__init__` set it.
# It is `Any` if the value of `sparse_output` is not known, and for a plain `OneHotEncoder` in an annotation.
# The real class has no type parameter, so `OneHotEncoder[...]` only works in an annotation that is not run, e.g. in quotes.
# The dtype of the encoded data is `Any`, like for the scalers in `_data.pyi`.
class OneHotEncoder(_BaseEncoder, Generic[_EncodedT_co]):
    _parameter_constraints: dict[str, Any] = ...

    categories: Literal["auto"] | list[Any]
    drop: Literal["first", "if_binary"] | ToCategory1D | None
    sparse_output: Bool
    dtype: _ToDType
    handle_unknown: _HandleUnknown
    min_frequency: Int | float | None
    max_categories: Int | None
    feature_name_combiner: Literal["concat"] | _FeatureNameCombiner

    # NOTE: This is `None` if no category is dropped, which is the default.
    drop_idx_: onp.Array1D[np.object_] | None
    _drop_idx_after_grouping: onp.Array1D[np.object_] | None
    _n_features_outs: list[int]

    # NOTE: The four overloads only differ in `sparse_output`: `True` gives sparse data, `False` gives an array, and a `bool`
    # variable gives `Any`. The first overload is for a flag without a type (`Any`). Without it, most type-checkers would
    # take the overload for sparse data. Nothing else matches it, because no value has the type `Never`.
    # `categories` must be a list: scikit-learn rejects a tuple. Its items are `Any`, because a more exact type like
    # `list[Sequence[str]]` would reject a `list[list[str]]`.
    @overload
    def __init__(
        self: OneHotEncoder[Any],
        /,
        *,
        categories: Literal["auto"] | list[Any] = "auto",
        drop: Literal["first", "if_binary"] | ToCategory1D | None = None,
        sparse_output: Never,
        dtype: _ToDType = ...,
        handle_unknown: _HandleUnknown = "error",
        min_frequency: Int | float | None = None,
        max_categories: Int | None = None,
        feature_name_combiner: Literal["concat"] | _FeatureNameCombiner = "concat",
    ) -> None: ...
    @overload
    def __init__(
        self: OneHotEncoder[_CSR],
        /,
        *,
        categories: Literal["auto"] | list[Any] = "auto",
        drop: Literal["first", "if_binary"] | ToCategory1D | None = None,
        sparse_output: Literal[True] = True,
        dtype: _ToDType = ...,
        handle_unknown: _HandleUnknown = "error",
        min_frequency: Int | float | None = None,
        max_categories: Int | None = None,
        feature_name_combiner: Literal["concat"] | _FeatureNameCombiner = "concat",
    ) -> None: ...
    @overload
    def __init__(
        self: OneHotEncoder[onp.Array2D[Any]],
        /,
        *,
        categories: Literal["auto"] | list[Any] = "auto",
        drop: Literal["first", "if_binary"] | ToCategory1D | None = None,
        sparse_output: Literal[False],
        dtype: _ToDType = ...,
        handle_unknown: _HandleUnknown = "error",
        min_frequency: Int | float | None = None,
        max_categories: Int | None = None,
        feature_name_combiner: Literal["concat"] | _FeatureNameCombiner = "concat",
    ) -> None: ...
    @overload
    def __init__(
        self: OneHotEncoder[Any],
        /,
        *,
        categories: Literal["auto"] | list[Any] = "auto",
        drop: Literal["first", "if_binary"] | ToCategory1D | None = None,
        sparse_output: Bool,
        dtype: _ToDType = ...,
        handle_unknown: _HandleUnknown = "error",
        min_frequency: Int | float | None = None,
        max_categories: Int | None = None,
        feature_name_combiner: Literal["concat"] | _FeatureNameCombiner = "concat",
    ) -> None: ...

    #
    def _map_drop_idx_to_infrequent(self, /, feature_idx: int, drop_idx: Int) -> Int: ...
    def _set_drop_idx(self, /) -> None: ...
    def _compute_transformed_categories(self, /, i: int, remove_dropped: bool = True) -> onp.Array1D[Any]: ...
    def _remove_dropped_categories(self, /, categories: onp.Array1D[Any], i: int) -> onp.Array1D[Any]: ...
    def _compute_n_features_outs(self, /) -> list[int]: ...

    #
    def fit(self, /, X: ToCategory2D, y: Any = None) -> Self: ...
    def transform(self, /, X: ToCategory2D) -> _EncodedT_co: ...
    # NOTE: The real class inherits this method. `**fit_params` is left out, because `fit` takes no other arguments.
    @override
    def fit_transform(self, /, X: ToCategory2D, y: Any = None) -> _EncodedT_co: ...
    # NOTE: The dtype of the result is `Any`, because it depends on the categories: text or numbers.
    def inverse_transform(self, /, X: onp.ToFloat2D | Sparse) -> onp.Array2D[Any]: ...

    #
    def get_feature_names_out(self, /, input_features: ToStr1D | None = None) -> onp.Array1D[np.object_]: ...
    def _check_get_feature_name_combiner(self, /) -> _FeatureNameCombiner: ...

# NOTE: This encoder gives each category a number. Its result is always an array, so it needs no type parameter.
class OrdinalEncoder(OneToOneFeatureMixin, _BaseEncoder):
    _parameter_constraints: dict[str, Any] = ...

    categories: Literal["auto"] | list[Any]
    dtype: _ToDType
    handle_unknown: Literal["error", "use_encoded_value"]
    unknown_value: Int | float | None
    encoded_missing_value: Int | float
    min_frequency: Int | float | None
    max_categories: Int | None

    # NOTE: For each feature with missing values, this holds the place of `nan` in its categories, e.g. `{0: 2}`.
    _missing_indices: dict[int, int]

    # NOTE: `unknown_value` is an integer or `np.nan`. `np.nan` is a `float`, and no type stands for this one value.
    # So every `float` is accepted here, although scikit-learn rejects a number like `2.5`.
    def __init__(
        self,
        /,
        *,
        categories: Literal["auto"] | list[Any] = "auto",
        dtype: _ToDType = ...,
        handle_unknown: Literal["error", "use_encoded_value"] = "error",
        unknown_value: Int | float | None = None,
        encoded_missing_value: Int | float = ...,
        min_frequency: Int | float | None = None,
        max_categories: Int | None = None,
    ) -> None: ...

    #
    def fit(self, /, X: ToCategory2D, y: Any = None) -> Self: ...
    # NOTE: The dtype of the result is the `dtype` of the encoder. It is `Any` here, like for the scalers in `_data.pyi`.
    def transform(self, /, X: ToCategory2D) -> onp.Array2D[Any]: ...
    # NOTE: The real class inherits this method. `**fit_params` is left out, because `fit` takes no other arguments.
    @override
    def fit_transform(self, /, X: ToCategory2D, y: Any = None) -> onp.Array2D[Any]: ...
    # NOTE: The dtype of the result is `Any`, because it depends on the categories: text or numbers.
    def inverse_transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[Any]: ...
