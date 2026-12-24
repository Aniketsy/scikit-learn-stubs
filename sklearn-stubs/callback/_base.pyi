from typing import Any, Literal

from ._callback_context import CallbackContext
from sklearn.utils._metadata_requests import _MetadataRequester

# The hooks that are called for each task of a fit, i.e. `sklearn.utils.metadata_routing.CALLBACK_METHODS`.
type _FitTaskHook = Literal["on_fit_task_begin", "on_fit_task_end"]

###

# NOTE: The hooks are there to be overridden. Their `estimator` is the estimator that is being fitted, which can be any
# object that supports callbacks, so it is annotated as `Any`. This way, a callback is able to annotate it as the kind of
# estimator that it is written for, without causing type-checkers to report the override as incompatible.

class BaseCallback:
    def setup(self, /, estimator: Any, context: CallbackContext) -> None: ...
    def teardown(self, /, estimator: Any, context: CallbackContext) -> None: ...

class FitCallback(BaseCallback, _MetadataRequester):
    # NOTE: At runtime, the parameters after `context` are `*, X=None, y=None, fitted_estimator=None`. A callback is expected
    # to override these two hooks with only the keyword-only parameters that it uses, and it can add the metadata that it
    # requests to them, e.g. `sample_weight=None`. The `*args` and `**kwargs` are there because type-checkers treat the
    # combination of `*args: Any` and `**kwargs: Any` as "any other parameters", so that such an override isn't reported as
    # incompatible. A hook is always called as `hook(estimator, context, **kwargs)`.
    def on_fit_task_begin(self, /, estimator: Any, context: CallbackContext, *args: Any, **kwargs: Any) -> None: ...
    # NOTE: The result tells the estimator whether to stop the current level of iterations. A hook that returns nothing
    # lets it continue.
    def on_fit_task_end(self, /, estimator: Any, context: CallbackContext, *args: Any, **kwargs: Any) -> bool | None: ...
    def _accept_sample_weight(self, /, hook_name: _FitTaskHook) -> bool: ...

class AutoPropagatedCallbackMixin:
    # NOTE: This is set by the setter of `max_propagation_depth`, so it does not exist before that.
    _max_propagation_depth: int | None

    @property
    def max_propagation_depth(self, /) -> int | None: ...
    # NOTE: The `/` comes after `value` here, because pyright otherwise does not check the type of what is assigned.
    @max_propagation_depth.setter
    def max_propagation_depth(self, value: int | None, /) -> None: ...
