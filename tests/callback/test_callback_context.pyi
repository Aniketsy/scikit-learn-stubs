import datetime as dt
import uuid
from contextlib import _GeneratorContextManager
from typing import Any, Self, assert_type

import numpy as np
import optype.numpy as onp

from sklearn.base import BaseEstimator
from sklearn.callback import CallbackContext, CallbackSupportMixin, with_callbacks
from sklearn.callback._callback_context import _from_reconstruction_attributes, get_context_path
from sklearn.utils import Bunch

class _Estimator(CallbackSupportMixin, BaseEstimator):
    n_iter_: int

    @with_callbacks
    def fit(self, X: onp.ToFloat2D, y: onp.ToFloat1D) -> Self: ...

# the data of a task can be passed as a function, which is only called if a callback asks for that data
def _get_X() -> onp.Array2D[np.float64]: ...
def _get_y() -> onp.Array1D[np.int64]: ...
def _get_attributes() -> dict[str, int]: ...

estimator: _Estimator
sub_estimator: BaseEstimator
context: CallbackContext
X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
weights: onp.Array1D[np.float64]
metadata: dict[str, onp.Array1D[np.float64]]

###
# the attributes

assert_type(context.task_name, str)
assert_type(context.task_id, int)
assert_type(context.max_subtasks, int | None)
assert_type(context.sequential_subtasks, bool)
assert_type(context.estimator_name, str)
assert_type(context.parent, CallbackContext | None)
assert_type(context.root_uuid, uuid.UUID)
assert_type(context.init_time, dt.datetime)
assert_type(context.source_estimator_name, str | None)
assert_type(context.source_task_name, str | None)

###
# subcontext

assert_type(context.subcontext(), CallbackContext)
assert_type(context.subcontext("iteration"), CallbackContext)
assert_type(context.subcontext(task_name="iteration", max_subtasks=10), CallbackContext)
assert_type(context.subcontext(task_name="fold", task_id=2, max_subtasks=None, sequential_subtasks=False), CallbackContext)
# a subtask can have subtasks of its own, unless it is a leaf (`max_subtasks=0`, which is the default)
assert_type(context.subcontext(max_subtasks=None).subcontext().parent, CallbackContext | None)

context.subcontext(task_id="first")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
context.subcontext(max_subtasks="unknown")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
context.subcontext(name="iteration")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# call_on_fit_task_begin and call_on_fit_task_end

# the context itself is returned, so that the root context can be created and used in one go
assert_type(context.call_on_fit_task_begin(estimator=estimator), CallbackContext)
assert_type(context.call_on_fit_task_begin(estimator=estimator, X=X, y=y), CallbackContext)
assert_type(estimator._init_callback_context().call_on_fit_task_begin(estimator=estimator, X=X, y=y), CallbackContext)
assert_type(context.call_on_fit_task_begin(estimator=estimator).subcontext(), CallbackContext)

# the result tells whether a callback asked to stop
assert_type(context.call_on_fit_task_end(estimator=estimator), bool)
assert_type(context.call_on_fit_task_end(estimator=estimator, X=X, y=y), bool)
assert_type(context.call_on_fit_task_end(estimator=estimator, X=_get_X, y=_get_y), bool)

# the metadata of the callbacks
assert_type(context.call_on_fit_task_begin(estimator=estimator, metadata=metadata), CallbackContext)
assert_type(context.call_on_fit_task_begin(estimator=estimator, metadata=Bunch(sample_weight=weights)), CallbackContext)
assert_type(context.call_on_fit_task_end(estimator=estimator, metadata={"sample_weight": weights}), bool)
assert_type(context.call_on_fit_task_end(estimator=estimator, metadata=None), bool)

# the attributes that make the estimator usable as the `fitted_estimator` of the callbacks
assert_type(context.call_on_fit_task_end(estimator=estimator, X=X, y=y, reconstruction_attributes={}), bool)
assert_type(context.call_on_fit_task_end(estimator=estimator, reconstruction_attributes={"n_iter_": 3}), bool)
assert_type(context.call_on_fit_task_end(estimator=estimator, reconstruction_attributes=_get_attributes), bool)
assert_type(context.call_on_fit_task_begin(estimator=estimator, reconstruction_attributes=None), CallbackContext)

context.call_on_fit_task_begin()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
context.call_on_fit_task_begin(estimator)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
context.call_on_fit_task_end(estimator, X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument, bad-argument-count]
context.call_on_fit_task_end(estimator=estimator, metadata=["sample_weight"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
context.call_on_fit_task_end(estimator=estimator, reconstruction_attributes=["n_iter_"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
context.call_on_fit_task_end(estimator=estimator, reconstruction_attributes=_get_X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
context.call_on_fit_task_end(estimator=estimator, fitted_estimator=estimator)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# propagate_callback_context

assert_type(context.propagate_callback_context(sub_estimator), _GeneratorContextManager[None])

with context.propagate_callback_context(sub_estimator) as nothing:
    assert_type(nothing, None)
    assert_type(sub_estimator.set_params(), BaseEstimator)

context.propagate_callback_context()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

###
# get_context_path

assert_type(get_context_path(context), list[CallbackContext])
assert_type(get_context_path(context)[0].root_uuid, uuid.UUID)

get_context_path()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
get_context_path(estimator)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the private helpers

assert_type(CallbackContext._from_estimator(estimator, "fit", 0, None, True), CallbackContext)
assert_type(
    CallbackContext._from_parent(context, task_name="iteration", task_id=0, max_subtasks=0, sequential_subtasks=True),
    CallbackContext,
)
assert_type(context._call_hooks(estimator, "on_fit_task_end", X=X, y=y, metadata={}, reconstruction_attributes=None), bool)
assert_type(context._route_metadata(metadata, "on_fit_task_begin"), Bunch)
assert_type(context._get_manual_routing_params(metadata, "on_fit_task_end"), dict[str, dict[str, dict[str, Any]]])
assert_type(_from_reconstruction_attributes(estimator, {"n_iter_": 3}), _Estimator)

context._call_hooks(estimator, "setup")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
