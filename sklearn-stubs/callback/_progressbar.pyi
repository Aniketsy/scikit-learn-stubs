import uuid
from collections.abc import Generator, Mapping, Sequence
from queue import Queue
from threading import Thread
from typing import Any, Final, override

from ._base import AutoPropagatedCallbackMixin, FitCallback
from ._callback_context import CallbackContext
from ._transport import Channel

# What a `ProgressBar` sends to the thread that displays the progress bars: the information about a task that begins or
# ends, and `None` once the fit is finished.
type _TaskInfoQueue = Queue[dict[str, Any] | None]

###

_run_queues: Final[dict[uuid.UUID, _TaskInfoQueue]] = ...
_run_monitors: Final[dict[uuid.UUID, RichProgressMonitor]] = ...

class ProgressBar(AutoPropagatedCallbackMixin, FitCallback):
    _disabled_runs: set[uuid.UUID]
    _channels: dict[uuid.UUID, Channel]

    # NOTE: Unlike most parameters that are validated as integers, this one does not accept the integers of numpy: they pass
    # the validation, but the setter of `max_propagation_depth` then raises for everything that is not an `int` or `None`.
    def __init__(self, /, max_propagation_depth: int | None = 1) -> None: ...
    @override
    def setup(self, /, estimator: Any, context: CallbackContext) -> None: ...
    @override
    def on_fit_task_begin(self, /, estimator: Any, context: CallbackContext) -> None: ...
    @override
    def on_fit_task_end(self, /, estimator: Any, context: CallbackContext) -> None: ...
    @override
    def teardown(self, /, estimator: Any, context: CallbackContext) -> None: ...

# NOTE: `_Progress`, `_StyledTimeRemainingColumn` and `_StyledPercentageColumn` are not here. They are subclasses of classes
# of `rich`, and are only defined if that library is installed, which scikit-learn does not require.

class RichProgressMonitor(Thread):
    queue: _TaskInfoQueue
    # NOTE: These two are set by `run`, so they do not exist before the thread is started.
    # a `rich.progress.Progress`
    progress_ctx: Any
    root_rich_task: RichTask | None

    def __init__(self, /, *, queue: _TaskInfoQueue) -> None: ...
    @override
    def run(self, /) -> None: ...
    def _on_task_begin(self, /, task_info: dict[str, Any]) -> None: ...
    def _on_task_end(self, /, task_info: dict[str, Any]) -> None: ...

class RichTask:
    children: dict[int, RichTask]
    depth: int
    # NOTE: This becomes `None` if the task ends while its number of subtasks is not known.
    completed: int | None
    total: int | None
    # NOTE: This is the id that `rich` gives to the progress bar. A leaf task has no progress bar, and no `id`.
    id: int

    # NOTE: `progress_ctx` is a `rich.progress.Progress`.
    def __init__(self, /, progress_ctx: Any, task_info: dict[str, Any], *, depth: int) -> None: ...
    @property
    def progress(self, /) -> float: ...
    def _format_task_description(self, /, task_info: Mapping[str, Any]) -> str: ...
    # NOTE: `path` holds the `task_id` of each task from this one down to the wanted one. The last item of the result is
    # `None` if that task has no `RichTask` yet.
    def get_descendants(self, /, path: Sequence[int]) -> list[RichTask | None]: ...
    def __iter__(self, /) -> Generator[RichTask]: ...
