from contextlib import _GeneratorContextManager
from typing import Any, Literal, Self, assert_type, override

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from sklearn.base import BaseEstimator, _fit_context, clone
from sklearn.callback import CallbackContext, CallbackSupportMixin, FitCallback, with_callbacks
from sklearn.callback._callback_support import MultiCallback, callback_management_context, validate_callbacks
from sklearn.callback._testing.callbacks import (
    FailingCallback,
    NotValidCallback,
    NotValidSetupPositionalCallback,
    RecordingAutoPropagatedCallback,
    RecordingCallback,
    StopFitCallback,
)
from sklearn.callback._testing.estimators import (
    HeterogeneousMetaEstimator,
    MaxIterEstimator,
    MetaEstimator,
    NoCallbackEstimator,
    NoSubtaskEstimator,
    ParentFitEstimator,
    ThirdPartyEstimator,
    WhileEstimator,
)
from sklearn.utils.metadata_routing import MetadataRouter

###
# Estimators like the ones that the users of scikit-learn write.

# the minimal example of scikit-learn's developer guide: an estimator that is not a `BaseEstimator`
class _ThirdParty(CallbackSupportMixin):
    def __init__(self, max_iter: int = 10) -> None: ...
    @with_callbacks
    def fit(self, X: onp.ToFloat2D, y: onp.ToFloat1D) -> Self: ...

class _Estimator(CallbackSupportMixin, BaseEstimator):
    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X: onp.ToFloat2D, y: onp.ToFloat1D | None = None) -> Self: ...

# like `LogisticRegression`, which warns if the callbacks are not supported by its solver
class _Solver(_Estimator):
    @override
    def set_callbacks(self, *callbacks: FitCallback) -> Self: ...

X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
weights: onp.Array1D[np.float64]

third_party: _ThirdParty
estimator: _Estimator
solver: _Solver
callback: RecordingCallback
other_callback: StopFitCallback
callbacks: list[FitCallback]
router: MetadataRouter
context: CallbackContext

###
# set_callbacks

assert_type(estimator.set_callbacks(callback), _Estimator)
assert_type(estimator.set_callbacks(callback, other_callback), _Estimator)
assert_type(estimator.set_callbacks(*callbacks), _Estimator)
# without arguments, the callbacks are removed
assert_type(estimator.set_callbacks(), _Estimator)
assert_type(third_party.set_callbacks(callback), _ThirdParty)
assert_type(solver.set_callbacks(callback), _Solver)
assert_type(_Estimator().set_callbacks(callback).fit(X, y), _Estimator)
# the callbacks are kept by `clone`
assert_type(clone(estimator.set_callbacks(callback)), _Estimator)

# the callbacks are passed as separate arguments, and each one has to be an instance of `FitCallback`
estimator.set_callbacks(callbacks)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
estimator.set_callbacks(RecordingCallback)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
estimator.set_callbacks(NotValidCallback())  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
estimator.set_callbacks(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
estimator.set_callbacks(callbacks=callbacks)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# with_callbacks

# the signature of the method is kept
assert_type(third_party.fit(X, y), _ThirdParty)
assert_type(third_party.fit(X=X, y=y), _ThirdParty)
assert_type(third_party.set_callbacks(callback).fit(X, y), _ThirdParty)

third_party.fit(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
third_party.fit(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
with_callbacks("fit")  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]

###
# the methods that an estimator uses in its `fit`

assert_type(estimator._init_callback_context(), CallbackContext)
assert_type(estimator._init_callback_context("fit", 0, 10, True), CallbackContext)
assert_type(estimator._init_callback_context(max_subtasks=10), CallbackContext)
assert_type(
    estimator._init_callback_context(task_name="partial_fit", task_id=1, max_subtasks=None, sequential_subtasks=False),
    CallbackContext,
)
assert_type(third_party._init_callback_context(max_subtasks=10), CallbackContext)

estimator._init_callback_context(max_subtasks="unknown")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
estimator._init_callback_context(task_id=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
estimator._init_callback_context(sequential=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

# the routing of the metadata that the callbacks request
assert_type(estimator.get_metadata_routing(), MetadataRouter)
assert_type(estimator._add_callback_routing(router), MetadataRouter)
assert_type(estimator._add_callback_routing(router, callers=["fit", "partial_fit"]), MetadataRouter)
assert_type(estimator._get_manual_callback_params(weights), dict[str, dict[str, Any]])
assert_type(estimator._get_manual_callback_params(None), dict[str, dict[str, Any]])

estimator._add_callback_routing()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
estimator._add_callback_routing(router, callers=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the private helpers

multi_callback = MultiCallback([callback, other_callback])
assert_type(multi_callback, MultiCallback)
assert_type(multi_callback[0], FitCallback)
assert_type(multi_callback.data, list[FitCallback])
assert_type(multi_callback.get_metadata_routing(), MetadataRouter)
assert_type(MultiCallback(), MultiCallback)

MultiCallback([estimator])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

# this is what raises an error for the objects that are not valid callbacks, so anything is accepted
assert_type(validate_callbacks([callback, other_callback]), None)
assert_type(validate_callbacks((callback, NotValidCallback(), NotValidSetupPositionalCallback())), None)

validate_callbacks(callback)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(callback_management_context(estimator), _GeneratorContextManager[None])

with callback_management_context(estimator) as nothing:
    assert_type(nothing, None)

callback_management_context()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

###
# the estimators and the callbacks that scikit-learn tests its callbacks with

max_iter_estimator = MaxIterEstimator(max_iter=10, computation_intensity=0.01)
assert_type(max_iter_estimator, MaxIterEstimator)
assert_type(max_iter_estimator.set_callbacks(callback), MaxIterEstimator)
assert_type(max_iter_estimator.fit(), MaxIterEstimator)
assert_type(max_iter_estimator.fit(X, y, sample_weight=weights), MaxIterEstimator)
assert_type(max_iter_estimator.n_iter_, int)
assert_type(max_iter_estimator.max_iter, int)
assert_type(max_iter_estimator.computation_intensity, float)
assert_type(max_iter_estimator.predict(X), onp.Array1D[npc.floating])
assert_type(max_iter_estimator.predict([[1, 2], [3, 4]]), onp.Array1D[npc.floating])
assert_type(max_iter_estimator.set_fit_request(sample_weight=True), MaxIterEstimator)
assert_type(WhileEstimator().set_callbacks(callback).fit(X, y), WhileEstimator)
assert_type(WhileEstimator().fit(X, y).n_iter_, int)
assert_type(WhileEstimator().fit(X, y).predict(X), onp.Array1D[npc.floating])
assert_type(ThirdPartyEstimator(max_iter=3).set_callbacks(callback).fit(), ThirdPartyEstimator)
assert_type(ParentFitEstimator().set_callbacks(callback).fit(X, y), ParentFitEstimator)
assert_type(ParentFitEstimator().set_fit_request(), ParentFitEstimator)
assert_type(NoSubtaskEstimator().set_callbacks(callback).fit(), NoSubtaskEstimator)
assert_type(NoCallbackEstimator().fit(X, y), NoCallbackEstimator)
assert_type(NoCallbackEstimator().fit(X, y).predict(X), onp.Array1D[np.float64])

# its `fit` does not accept metadata, so there is none to request either
ParentFitEstimator().fit(X, y, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
ParentFitEstimator().set_fit_request(sample_weight=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# and this one does not support callbacks, and its `predict` needs an array
NoCallbackEstimator().set_callbacks(callback)  # type: ignore[attr-defined]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # pyrefly: ignore[missing-attribute]
NoCallbackEstimator().predict([[1, 2], [3, 4]])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

meta_estimator = MetaEstimator(max_iter_estimator, n_outer=2, n_inner=3, n_jobs=2, prefer="threads")
assert_type(meta_estimator, MetaEstimator)
assert_type(meta_estimator.n_jobs, int | None)
assert_type(meta_estimator.set_callbacks(RecordingAutoPropagatedCallback()).fit(X, y), MetaEstimator)
assert_type(meta_estimator.get_metadata_routing(), MetadataRouter)
assert_type(MetaEstimator(estimator=MetaEstimator(max_iter_estimator)).fit(), MetaEstimator)
assert_type(
    HeterogeneousMetaEstimator([max_iter_estimator, None, None]).set_callbacks(callback).fit(), HeterogeneousMetaEstimator
)
# the estimators can be any collection
assert_type(HeterogeneousMetaEstimator((max_iter_estimator, None)).fit(X, y), HeterogeneousMetaEstimator)

MetaEstimator()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
MetaEstimator(max_iter_estimator, prefer="loky")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the callbacks
assert_type(callback.record, list[dict[str, Any]])
assert_type(callback.count_hooks("setup"), int)
assert_type(callback.count_hooks("on_fit_task_end"), int)
assert_type(FailingCallback(fail_at="teardown").count_hooks("teardown"), int)
assert_type(RecordingAutoPropagatedCallback().max_propagation_depth, int | None)
# this one always asks to stop the fit
assert_type(other_callback.on_fit_task_end(estimator, context), Literal[True])

FailingCallback(fail_at="fit")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
