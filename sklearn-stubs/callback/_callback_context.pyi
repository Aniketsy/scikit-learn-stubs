import datetime as dt
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import _GeneratorContextManager
from functools import _lru_cache_wrapper
from typing import Any, Final, Self

from ._base import FitCallback, _FitTaskHook
from sklearn.utils._bunch import Bunch
from sklearn.utils._metadata_requests import MetadataRouter

# The attributes to set on a copy of the estimator, which then is the `fitted_estimator` of the hooks. They can also be
# passed as a function that returns them, so that they are only computed if a callback asks for the `fitted_estimator`.
type _ToReconstructionAttributes = Mapping[str, object] | Callable[[], Mapping[str, object] | None]

###

# NOTE: This is `inspect.signature` with a cache. In typeshed, the type argument of `_lru_cache_wrapper` is the type that is
# returned, but basedpython expects the type of the wrapped function there. `Any` is the only one that both accept.
_cached_signature: Final[_lru_cache_wrapper[Any]] = ...

class CallbackContext:
    task_name: str
    task_id: int
    max_subtasks: int | None
    sequential_subtasks: bool
    estimator_name: str
    parent: CallbackContext | None
    root_uuid: uuid.UUID
    init_time: dt.datetime
    source_estimator_name: str | None
    source_task_name: str | None

    # the callbacks of the estimator: an empty `list` if it has none
    _callbacks: Sequence[FitCallback]
    _callbacks_routing: MetadataRouter | None
    _children_ids: tuple[int, ...]
    _propagation_depth: int
    # NOTE: Only the root context of an estimator has this one.
    _subestimator_support_warnings: set[tuple[str, str]]
    # NOTE: This one only exists once callbacks have been propagated to a sub-estimator.
    _propagated_callbacks: list[FitCallback]

    @classmethod
    def _from_estimator(
        cls, /, estimator: object, task_name: str, task_id: int, max_subtasks: int | None, sequential_subtasks: bool
    ) -> Self: ...
    @classmethod
    def _from_parent(
        cls,
        /,
        parent_context: CallbackContext,
        *,
        task_name: str,
        task_id: int,
        max_subtasks: int | None,
        sequential_subtasks: bool,
    ) -> Self: ...
    def _add_child(self, /, child_context: CallbackContext) -> None: ...
    def _merge_with(self, /, other_context: CallbackContext) -> None: ...
    def subcontext(
        self, /, task_name: str = "", task_id: int | None = None, max_subtasks: int | None = 0, sequential_subtasks: bool = True
    ) -> CallbackContext: ...
    # NOTE: `kwargs` are the arguments of `call_on_fit_task_begin`, except for `estimator`.
    def _call_hooks(self, /, estimator: object, hook_name: _FitTaskHook, **kwargs: Any) -> bool: ...
    # NOTE: `X` and `y` can also be passed as a function that returns them, so that they are only computed if a callback
    # asks for them.
    # NOTE: The developer guide documents the result as `None`, but the context itself is returned.
    def call_on_fit_task_begin(
        self,
        /,
        *,
        estimator: object,
        X: object = None,
        y: object = None,
        metadata: Mapping[str, object] | None = None,
        reconstruction_attributes: _ToReconstructionAttributes | None = None,
    ) -> Self: ...
    def call_on_fit_task_end(
        self,
        /,
        *,
        estimator: object,
        X: object = None,
        y: object = None,
        metadata: Mapping[str, object] | None = None,
        reconstruction_attributes: _ToReconstructionAttributes | None = None,
    ) -> bool: ...
    def _route_metadata(self, /, metadata: Mapping[str, object], hook_name: _FitTaskHook) -> Bunch: ...
    def _get_manual_routing_params(
        self, /, metadata: Mapping[str, object], hook_name: _FitTaskHook
    ) -> dict[str, dict[str, dict[str, Any]]]: ...
    def propagate_callback_context(self, /, sub_estimator: object) -> _GeneratorContextManager[None]: ...

def _from_reconstruction_attributes[EstimatorT](
    estimator: EstimatorT, reconstruction_attributes: Mapping[str, object]
) -> EstimatorT: ...
def get_context_path(context: CallbackContext) -> list[CallbackContext]: ...
