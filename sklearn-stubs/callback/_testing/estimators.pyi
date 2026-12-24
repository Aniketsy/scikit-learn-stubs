from collections.abc import Collection, Mapping
from typing import Any, ClassVar, Literal, Self, override

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from sklearn.base import BaseEstimator
from sklearn.callback import CallbackSupportMixin
from sklearn.callback._callback_context import CallbackContext
from sklearn.utils._bunch import Bunch
from sklearn.utils._metadata_requests import MetadataRouter

# NOTE: The data that is passed to `fit` is only handed to the callbacks, so anything is accepted there.

class MaxIterEstimator(CallbackSupportMixin, BaseEstimator):
    _parameter_constraints: ClassVar[dict[str, Any]] = ...

    max_iter: int
    computation_intensity: float
    n_iter_: int

    def __init__(self, /, max_iter: int = 20, computation_intensity: float = 0.001) -> None: ...
    def fit(self, /, X: Any = None, y: Any = None, sample_weight: Any = None, **fit_params: Any) -> Self: ...
    def predict(self, /, X: onp.ToFloat2D) -> onp.Array1D[npc.floating]: ...
    # NOTE: This method is generated at runtime, from the metadata that `fit` accepts.
    @override
    def set_fit_request(self, /, *, sample_weight: bool | str | None = "$UNCHANGED$") -> Self: ...

class WhileEstimator(CallbackSupportMixin, BaseEstimator):
    _parameter_constraints: ClassVar[dict[str, Any]] = ...

    computation_intensity: float
    n_iter_: int

    def __init__(self, /, computation_intensity: float = 0.001) -> None: ...
    def fit(self, /, X: Any = None, y: Any = None) -> Self: ...
    def predict(self, /, X: onp.ToFloat2D) -> onp.Array1D[npc.floating]: ...

class ThirdPartyEstimator(CallbackSupportMixin):
    max_iter: int
    computation_intensity: float
    n_iter_: int

    def __init__(self, /, max_iter: int = 20, computation_intensity: float = 0.001) -> None: ...
    def fit(self, /, X: Any = None, y: Any = None) -> Self: ...

# NOTE: Its `fit` does not accept the `sample_weight` and the other metadata that the one of its parent class does, which
# type-checkers report as an incompatible override. The same goes for `set_fit_request`.
class ParentFitEstimator(MaxIterEstimator):
    _parameter_constraints: ClassVar[dict[str, Any]] = ...

    def __init__(self, /, max_iter: int = 20, computation_intensity: float = 0.001) -> None: ...
    @override
    def fit(self, /, X: Any = None, y: Any = None) -> Self: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
    @override
    def set_fit_request(self, /) -> Self: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]

class NoCallbackEstimator(BaseEstimator):
    max_iter: int
    computation_intensity: float

    def __init__(self, /, max_iter: int = 20, computation_intensity: float = 0.001) -> None: ...
    def fit(self, /, X: Any = None, y: Any = None) -> Self: ...
    def predict(self, /, X: onp.ArrayND) -> onp.Array1D[np.float64]: ...

class MetaEstimator(CallbackSupportMixin, BaseEstimator):
    _parameter_constraints: ClassVar[dict[str, Any]] = ...

    # TODO: annotate this once there is a type for estimators
    estimator: Any
    n_outer: int
    n_inner: int
    n_jobs: int | None
    prefer: Literal["processes", "threads"] | None

    def __init__(
        self,
        /,
        estimator: Any,
        n_outer: int = 4,
        n_inner: int = 3,
        n_jobs: int | None = None,
        prefer: Literal["processes", "threads"] | None = "processes",
    ) -> None: ...
    def fit(self, /, X: Any = None, y: Any = None, **fit_params: Any) -> Self: ...
    @override
    def get_metadata_routing(self, /) -> MetadataRouter: ...

# NOTE: `callback_params` holds the metadata of the callbacks by the name of the hook, and `fit_params` is the metadata
# that is passed to the `fit` of the copies of `inner_estimator`.
def _fit_subestimator(
    meta_estimator: MetaEstimator,
    inner_estimator: Any,
    *,
    X: Any,
    y: Any,
    fit_params: Mapping[str, Any],
    callback_params: Bunch,
    outer_callback_ctx: CallbackContext,
) -> None: ...

class HeterogeneousMetaEstimator(CallbackSupportMixin):
    # NOTE: The estimators to fit, of which those that are `None` are skipped.
    estimators: Collection[Any]

    def __init__(self, /, estimators: Collection[Any]) -> None: ...
    def fit(self, /, X: Any = None, y: Any = None) -> Self: ...

class NoSubtaskEstimator(CallbackSupportMixin, BaseEstimator):
    def fit(self, /, X: Any = None, y: Any = None) -> Self: ...
