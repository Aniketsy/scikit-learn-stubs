from typing import Self, assert_type, override

import numpy as np
import optype.numpy as onp

from sklearn.callback import CallbackContext, FitCallback, ScoringMonitor
from sklearn.callback._callback_support import MultiCallback
from sklearn.callback._testing.callbacks import RecordingCallback, SampleWeightCallback
from sklearn.callback._testing.estimators import MaxIterEstimator, MetaEstimator
from sklearn.utils.metadata_routing import MetadataRequest, MetadataRouter, get_routing_for_object

# a callback requests metadata by declaring it in its hooks, which makes scikit-learn generate the methods below
class _Callback(FitCallback):
    @override
    def on_fit_task_begin(
        self, estimator: object, context: CallbackContext, *, sample_weight: onp.ToFloat1D | None = None
    ) -> None: ...
    @override
    def on_fit_task_end(
        self,
        estimator: object,
        context: CallbackContext,
        *,
        sample_weight: onp.ToFloat1D | None = None,
        groups: onp.ToInt1D | None = None,
    ) -> None: ...
    @override
    def set_on_fit_task_begin_request(self, *, sample_weight: bool | str | None = "$UNCHANGED$") -> Self: ...
    @override
    def set_on_fit_task_end_request(
        self, *, groups: bool | str | None = "$UNCHANGED$", sample_weight: bool | str | None = "$UNCHANGED$"
    ) -> Self: ...

# they can also be used without declaring them
class _Undeclared(FitCallback):
    @override
    def on_fit_task_end(
        self, estimator: object, context: CallbackContext, *, sample_weight: onp.ToFloat1D | None = None
    ) -> None: ...

X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
weights: onp.Array1D[np.float64]

callback: _Callback
undeclared: _Undeclared
recording_callback: RecordingCallback
sample_weight_callback: SampleWeightCallback
scoring_monitor: ScoringMonitor

###
# requesting metadata

assert_type(callback.set_on_fit_task_begin_request(sample_weight=True), _Callback)
assert_type(callback.set_on_fit_task_end_request(sample_weight="weights", groups=False), _Callback)
assert_type(callback.set_on_fit_task_end_request(groups=None), _Callback)
assert_type(callback.set_on_fit_task_begin_request(sample_weight=True).set_on_fit_task_end_request(groups=True), _Callback)
assert_type(undeclared.set_on_fit_task_end_request(sample_weight=True), _Undeclared)

callback.set_on_fit_task_begin_request(groups=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
callback.set_on_fit_task_end_request(True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
callback.set_on_fit_task_end_request(sample_weight=1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the callbacks that scikit-learn tests the routing with
assert_type(recording_callback.set_on_fit_task_begin_request(requested_arg_begin="foo"), RecordingCallback)
assert_type(recording_callback.set_on_fit_task_end_request(requested_arg_end=True), RecordingCallback)
assert_type(sample_weight_callback.set_on_fit_task_begin_request(sample_weight=True), SampleWeightCallback)
assert_type(sample_weight_callback.set_on_fit_task_end_request(sample_weight="bar"), SampleWeightCallback)
assert_type(sample_weight_callback._accept_sample_weight("on_fit_task_begin"), bool)

recording_callback.set_on_fit_task_begin_request(requested_arg_end=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
sample_weight_callback.set_on_fit_task_end_request(requested_arg_end=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# the routing

assert_type(callback.get_metadata_routing(), MetadataRequest | MetadataRouter)
assert_type(get_routing_for_object(callback), MetadataRequest | MetadataRouter)
# the callbacks of an estimator are routed to as one object
assert_type(get_routing_for_object(MultiCallback([callback, recording_callback])), MetadataRouter)
# a callback that routes metadata itself
assert_type(get_routing_for_object(scoring_monitor), MetadataRouter)

# the metadata is passed to the `fit` of the estimator, under the names that the callbacks requested it with
estimator = MaxIterEstimator().set_callbacks(recording_callback, sample_weight_callback)
assert_type(estimator.get_metadata_routing(), MetadataRouter)
assert_type(estimator.fit(X, y, sample_weight=weights, foo="val_1", requested_arg_end="val_2"), MaxIterEstimator)
# a meta-estimator passes it on to the estimator that has the callbacks
assert_type(MetaEstimator(estimator=estimator, n_jobs=2).fit(X, y, foo="val_1", requested_arg_end="val_2"), MetaEstimator)
