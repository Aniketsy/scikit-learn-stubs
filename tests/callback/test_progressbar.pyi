import uuid
from queue import Queue
from threading import Thread
from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from sklearn.base import BaseEstimator
from sklearn.callback import AutoPropagatedCallbackMixin, CallbackContext, FitCallback, ProgressBar
from sklearn.callback._progressbar import RichProgressMonitor, RichTask, _run_monitors, _run_queues
from sklearn.callback._testing.estimators import MaxIterEstimator, MetaEstimator, NoSubtaskEstimator

estimator: BaseEstimator
context: CallbackContext
X: onp.Array2D[np.float64]

progress_bar: ProgressBar
queue: Queue[dict[str, Any] | None]
monitor: RichProgressMonitor
rich_task: RichTask
task_info: dict[str, Any]
# a `rich.progress.Progress`
progress_ctx: Any

###
# ProgressBar

assert_type(ProgressBar(), ProgressBar)
assert_type(ProgressBar(2), ProgressBar)
assert_type(ProgressBar(max_propagation_depth=0), ProgressBar)
# the progress of all levels of estimators is displayed
assert_type(ProgressBar(max_propagation_depth=None), ProgressBar)
assert_type(progress_bar.max_propagation_depth, int | None)

ProgressBar(max_propagation_depth="all")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ProgressBar(max_propagation_depth=1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# unlike most integer parameters, this one has to be an `int`: scikit-learn raises for an integer of numpy
ProgressBar(max_propagation_depth=np.int64(1))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ProgressBar(1, 2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

# it is a callback that is propagated to the sub-estimators
fit_callbacks: list[FitCallback] = [progress_bar]
auto_propagated: list[AutoPropagatedCallbackMixin] = [progress_bar]

assert_type(MaxIterEstimator().set_callbacks(progress_bar).fit(), MaxIterEstimator)
assert_type(NoSubtaskEstimator().set_callbacks(ProgressBar()).fit(), NoSubtaskEstimator)
assert_type(MetaEstimator(MaxIterEstimator(), n_outer=2, n_inner=1).set_callbacks(progress_bar).fit(), MetaEstimator)

# the hooks
assert_type(progress_bar.setup(estimator, context), None)
assert_type(progress_bar.on_fit_task_begin(estimator, context), None)
assert_type(progress_bar.on_fit_task_end(estimator, context), None)
assert_type(progress_bar.teardown(estimator, context), None)

# it does not use the data of a task
progress_bar.on_fit_task_begin(estimator, context, X=X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
progress_bar.on_fit_task_end(estimator, context, fitted_estimator=estimator)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# the thread that displays the progress bars

assert_type(RichProgressMonitor(queue=queue), RichProgressMonitor)
assert_type(monitor.queue, Queue[dict[str, Any] | None])
assert_type(monitor.root_rich_task, RichTask | None)
assert_type(monitor.run(), None)
assert_type(monitor.start(), None)
assert_type(monitor.join(), None)
threads: list[Thread] = [monitor]

assert_type(_run_queues, dict[uuid.UUID, Queue[dict[str, Any] | None]])
assert_type(_run_monitors, dict[uuid.UUID, RichProgressMonitor])
assert_type(_run_queues[context.root_uuid].put(None), None)

RichProgressMonitor()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
RichProgressMonitor(queue)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
RichProgressMonitor(queue=[])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# a progress bar

assert_type(RichTask(progress_ctx, task_info, depth=0), RichTask)
assert_type(RichTask(progress_ctx=progress_ctx, task_info={}, depth=1), RichTask)
assert_type(rich_task.progress, float)
assert_type(rich_task.children, dict[int, RichTask])
assert_type(rich_task.depth, int)
assert_type(rich_task.completed, int | None)
assert_type(rich_task.total, int | None)
assert_type(rich_task.id, int)
assert_type(rich_task.get_descendants([0, 2, 1]), list[RichTask | None])
assert_type(list(rich_task), list[RichTask])
assert_type(rich_task._format_task_description(task_info), str)

RichTask(progress_ctx, task_info)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
RichTask(progress_ctx, task_info, 0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
rich_task.get_descendants(0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
