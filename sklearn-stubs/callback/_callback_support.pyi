from collections import UserList
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import _GeneratorContextManager
from typing import Any, Self

from ._base import FitCallback
from ._callback_context import CallbackContext
from sklearn.utils._metadata_requests import MetadataRouter

class MultiCallback(UserList[FitCallback]):
    def get_metadata_routing(self, /) -> MetadataRouter: ...

# NOTE: This is what rejects the objects that are not a `FitCallback`, so it accepts any object.
def validate_callbacks(callbacks: Sequence[object]) -> None: ...

class CallbackSupportMixin:
    # NOTE: These attributes do not always exist. `_skl_callbacks` is there as long as callbacks are registered, and the
    # other ones only while the estimator is being fitted: `_parent_callback_ctx` is set by the meta-estimator that fits it.
    _skl_callbacks: MultiCallback
    _callback_fit_ctx: CallbackContext
    _skl_callbacks_to_teardown: list[FitCallback]
    _parent_callback_ctx: CallbackContext

    def set_callbacks(self, /, *callbacks: FitCallback) -> Self: ...
    def _set_callbacks(self, /, callbacks: Collection[FitCallback]) -> Self: ...
    def _init_callback_context(
        self, /, task_name: str = "fit", task_id: int = 0, max_subtasks: int | None = 0, sequential_subtasks: bool = True
    ) -> CallbackContext: ...
    def _add_callback_routing(self, /, router: MetadataRouter, callers: Iterable[str] = ("fit",)) -> MetadataRouter: ...
    # NOTE: This requires the estimator to be able to request metadata as well, like every `BaseEstimator` is.
    def get_metadata_routing(self, /) -> MetadataRouter: ...
    def _get_manual_callback_params(self, /, sample_weight: object) -> dict[str, dict[str, Any]]: ...

def callback_management_context(estimator: object) -> _GeneratorContextManager[None]: ...
def with_callbacks[FuncT: Callable[..., object]](method: FuncT) -> FuncT: ...
