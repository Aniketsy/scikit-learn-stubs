from typing import Self, assert_type, override

import numpy as np
import optype.numpy as onp

from sklearn.base import BaseEstimator
from sklearn.callback import AutoPropagatedCallbackMixin, CallbackContext, FitCallback
from sklearn.callback._base import BaseCallback
from sklearn.utils.metadata_routing import MetadataRequest, MetadataRouter, _MetadataRequester

###
# Callbacks like the ones that the users of scikit-learn write.

# the minimal example of scikit-learn's developer guide: a hook only declares the keyword-only arguments that it uses
class _Printer(FitCallback):
    @override
    def setup(self, estimator: object, context: CallbackContext) -> None: ...
    @override
    def teardown(self, estimator: object, context: CallbackContext) -> None: ...
    @override
    def on_fit_task_begin(self, estimator: object, context: CallbackContext, *, X: onp.ToFloat2D | None = None) -> None: ...
    @override
    def on_fit_task_end(
        self,
        estimator: object,
        context: CallbackContext,
        *,
        X: onp.ToFloat2D | None = None,
        y: onp.ToFloat1D | None = None,
        fitted_estimator: BaseEstimator | None = None,
    ) -> None: ...

# the estimator can be annotated as the kind of estimator that the callback is written for
class _EarlyStopping(FitCallback):
    def __init__(self, patience: int = 5) -> None: ...
    # the estimator is asked to stop by returning `True`
    @override
    def on_fit_task_end(
        self, estimator: BaseEstimator, context: CallbackContext, *, fitted_estimator: BaseEstimator | None = None
    ) -> bool: ...

# the metadata that a callback requests is added to the hook
class _Weighted(FitCallback):
    @override
    def on_fit_task_end(
        self, estimator: object, context: CallbackContext, *, sample_weight: onp.ToFloat1D | None = None
    ) -> None: ...
    @override
    def _accept_sample_weight(self, hook_name: str) -> bool: ...
    # the signature of the method that scikit-learn generates at runtime
    @override
    def set_on_fit_task_end_request(self, *, sample_weight: bool | str | None = "$UNCHANGED$") -> Self: ...

class _AutoPropagated(AutoPropagatedCallbackMixin, FitCallback):
    def __init__(self, max_propagation_depth: int | None = 2) -> None: ...
    @override
    def on_fit_task_begin(
        self, estimator: object, context: CallbackContext, *, X: onp.ToFloat2D | None = None, y: onp.ToFloat1D | None = None
    ) -> None: ...
    @override
    def on_fit_task_end(
        self, estimator: object, context: CallbackContext, *, X: onp.ToFloat2D | None = None, y: onp.ToFloat1D | None = None
    ) -> None: ...

# the estimator and the context are passed to `setup` and `teardown`, and nothing else
class _SetupWithData(FitCallback):
    @override
    def setup(self, estimator: object, context: CallbackContext, X: onp.ToFloat2D) -> None: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]

class _TeardownWithoutContext(FitCallback):
    @override
    def teardown(self, estimator: object) -> None: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]

# `on_fit_task_end` tells whether to stop
class _WrongResult(FitCallback):
    @override
    def on_fit_task_end(self, estimator: object, context: CallbackContext) -> str: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]

estimator: BaseEstimator
context: CallbackContext
X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
weights: onp.Array1D[np.float64]

base_callback: BaseCallback
fit_callback: FitCallback
printer: _Printer
early_stopping: _EarlyStopping
weighted: _Weighted
auto_propagated: _AutoPropagated

###
# BaseCallback

assert_type(base_callback.setup(estimator, context), None)
assert_type(base_callback.teardown(estimator, context), None)
# the estimator that is being fitted passes them by keyword
assert_type(base_callback.setup(estimator=estimator, context=context), None)
assert_type(base_callback.teardown(estimator=estimator, context=context), None)

base_callback.setup(estimator)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
base_callback.setup(estimator, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
base_callback.teardown(estimator, context, X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# FitCallback

assert_type(FitCallback(), FitCallback)
assert_type(fit_callback.setup(estimator, context), None)
assert_type(fit_callback.teardown(estimator, context), None)
assert_type(fit_callback.on_fit_task_begin(estimator, context), None)
assert_type(fit_callback.on_fit_task_begin(estimator, context, X=X, y=y, fitted_estimator=estimator), None)
assert_type(fit_callback.on_fit_task_end(estimator, context), bool | None)
assert_type(fit_callback.on_fit_task_end(estimator, context, X=X, y=y, fitted_estimator=estimator), bool | None)
assert_type(fit_callback._accept_sample_weight("on_fit_task_begin"), bool)
assert_type(fit_callback._accept_sample_weight("on_fit_task_end"), bool)

fit_callback.on_fit_task_begin(estimator)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
fit_callback.on_fit_task_end(estimator, "fit")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
fit_callback._accept_sample_weight("setup")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# it is a `BaseCallback` that can request metadata
base_callbacks: list[BaseCallback] = [fit_callback, printer, auto_propagated]
requesters: list[_MetadataRequester] = [fit_callback, printer, auto_propagated]
assert_type(fit_callback.get_metadata_routing(), MetadataRequest | MetadataRouter)
assert_type(printer.get_metadata_routing(), MetadataRequest | MetadataRouter)

# the callbacks of the users
assert_type(printer.setup(estimator, context), None)
assert_type(printer.on_fit_task_begin(estimator, context), None)
assert_type(printer.on_fit_task_begin(estimator, context, X=X), None)
assert_type(printer.on_fit_task_end(estimator, context, X=X, y=y, fitted_estimator=estimator), None)
assert_type(early_stopping.on_fit_task_end(estimator, context, fitted_estimator=estimator), bool)
assert_type(weighted.on_fit_task_end(estimator, context, sample_weight=weights), None)
assert_type(weighted._accept_sample_weight("on_fit_task_end"), bool)
assert_type(weighted.set_on_fit_task_end_request(sample_weight=True), _Weighted)
assert_type(weighted.set_on_fit_task_end_request(sample_weight="weights"), _Weighted)

# their hooks only accept what they declare
printer.on_fit_task_begin(estimator, context, y=y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
printer.on_fit_task_begin(estimator, context, X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
weighted.set_on_fit_task_end_request(X=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# AutoPropagatedCallbackMixin

assert_type(auto_propagated.max_propagation_depth, int | None)

auto_propagated.max_propagation_depth = 3
auto_propagated.max_propagation_depth = 0
# `None` propagates the callback to the sub-estimators at all levels
auto_propagated.max_propagation_depth = None

auto_propagated.max_propagation_depth = "3"  # type: ignore[assignment]  # pyright: ignore[reportAttributeAccessIssue]  # pyrefly: ignore[bad-argument-type]
auto_propagated.max_propagation_depth = 1.5  # type: ignore[assignment]  # pyright: ignore[reportAttributeAccessIssue]  # pyrefly: ignore[bad-argument-type]
# the integers of numpy are rejected as well
auto_propagated.max_propagation_depth = np.int64(3)  # type: ignore[assignment]  # pyright: ignore[reportAttributeAccessIssue]  # pyrefly: ignore[bad-argument-type]

mixins: list[AutoPropagatedCallbackMixin] = [auto_propagated]
callbacks: list[FitCallback] = [auto_propagated, printer]

# the mixin on its own is not a callback, and a callback is only auto-propagated if it inherits from the mixin
not_a_callback: FitCallback = AutoPropagatedCallbackMixin()  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
not_auto_propagated: AutoPropagatedCallbackMixin = printer  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
