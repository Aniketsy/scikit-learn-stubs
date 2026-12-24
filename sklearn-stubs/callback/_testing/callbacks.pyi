from typing import Any, Literal, Self, override

from sklearn.callback import AutoPropagatedCallbackMixin, FitCallback
from sklearn.callback._base import _FitTaskHook
from sklearn.callback._callback_context import CallbackContext
from sklearn.callback._transport import Channel

type _HookName = Literal["setup", "on_fit_task_begin", "on_fit_task_end", "teardown"]

###

# NOTE: Several of the callbacks below override a hook of `RecordingCallback` with fewer parameters. Type-checkers report
# that as an incompatible override, hence the ignore comments. The same goes for the `set_{hook}_request` methods, which are
# generated at runtime from the metadata that the hook of the class accepts.

class RecordingCallback(FitCallback):
    # NOTE: Each call of a hook is recorded as a `dict` with its "name", "estimator", and "context", and with the other
    # arguments as "kwargs" in case of `on_fit_task_begin` and `on_fit_task_end`.
    record: list[dict[str, Any]]
    _channel: Channel

    def __init__(self, /) -> None: ...
    @override
    def __getstate__(self, /) -> dict[str, Any]: ...
    @override
    def setup(self, /, estimator: Any, context: CallbackContext) -> None: ...
    @override
    def on_fit_task_begin(
        self,
        /,
        estimator: Any,
        context: CallbackContext,
        *,
        X: Any = None,
        y: Any = None,
        fitted_estimator: Any = None,
        requested_arg_begin: Any = None,
    ) -> None: ...
    @override
    def on_fit_task_end(
        self,
        /,
        estimator: Any,
        context: CallbackContext,
        *,
        X: Any = None,
        y: Any = None,
        fitted_estimator: Any = None,
        requested_arg_end: Any = None,
    ) -> None: ...
    @override
    def teardown(self, /, estimator: Any, context: CallbackContext) -> None: ...
    def count_hooks(self, /, hook_name: str) -> int: ...
    @override
    def set_on_fit_task_begin_request(self, /, *, requested_arg_begin: bool | str | None = "$UNCHANGED$") -> Self: ...
    @override
    def set_on_fit_task_end_request(self, /, *, requested_arg_end: bool | str | None = "$UNCHANGED$") -> Self: ...

class RecordingAutoPropagatedCallback(AutoPropagatedCallbackMixin, RecordingCallback):
    _max_propagation_depth: int | None = None

class NotValidCallback: ...

class NotValidSetupPositionalCallback(RecordingCallback):
    @override
    def setup(self, /, estimator: Any, context: CallbackContext, not_valid_arg: object = None) -> None: ...

class NotValidSetupKwargOnlyCallback(RecordingCallback):
    @override
    def setup(self, /, estimator: Any, context: CallbackContext, *, not_valid_kwarg: object = None) -> None: ...

class NotValidFitTaskBeginCallback(RecordingCallback):
    @override
    def on_fit_task_begin(self, /, estimator: Any, context: CallbackContext, not_valid_kwarg: object = None) -> None: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
    @override
    def set_on_fit_task_begin_request(self, /, *, not_valid_kwarg: bool | str | None = "$UNCHANGED$") -> Self: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]

class FailingCallback(RecordingCallback):
    fail_at: _HookName | None

    def __init__(self, /, fail_at: _HookName | None = None) -> None: ...
    @override
    def setup(self, /, estimator: Any, context: CallbackContext) -> None: ...
    @override
    def on_fit_task_begin(self, /, estimator: Any, context: CallbackContext) -> None: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
    @override
    def on_fit_task_end(self, /, estimator: Any, context: CallbackContext) -> None: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
    @override
    def teardown(self, /, estimator: Any, context: CallbackContext) -> None: ...
    @override
    def set_on_fit_task_begin_request(self, /) -> Self: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
    @override
    def set_on_fit_task_end_request(self, /) -> Self: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]

class StopFitCallback(RecordingCallback):
    @override
    def on_fit_task_end(self, /, estimator: Any, context: CallbackContext) -> Literal[True]: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
    @override
    def set_on_fit_task_end_request(self, /) -> Self: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]

class NotRequiredKwargsCallback(RecordingCallback):
    @override
    def on_fit_task_end(self, /, estimator: Any, context: CallbackContext, *, X: Any = None, y: Any = None) -> None: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
    @override
    def set_on_fit_task_end_request(self, /) -> Self: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]

class SampleWeightCallback(RecordingCallback):
    @override
    def on_fit_task_begin(  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
        self, /, estimator: Any, context: CallbackContext, *, X: Any = None, y: Any = None, sample_weight: Any = None
    ) -> None: ...
    @override
    def on_fit_task_end(  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
        self, /, estimator: Any, context: CallbackContext, *, X: Any = None, y: Any = None, sample_weight: Any = None
    ) -> None: ...
    @override
    def _accept_sample_weight(self, /, hook_name: _FitTaskHook) -> bool: ...
    @override
    def set_on_fit_task_begin_request(self, /, *, sample_weight: bool | str | None = "$UNCHANGED$") -> Self: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
    @override
    def set_on_fit_task_end_request(self, /, *, sample_weight: bool | str | None = "$UNCHANGED$") -> Self: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
