import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Self, overload, override

from ._base import FitCallback, _FitTaskHook
from ._callback_context import CallbackContext
from ._transport import Channel
from sklearn._typing import Bool, ScorerCallable
from sklearn.metrics._scorer import _MultimetricScorer
from sklearn.utils._bunch import Bunch
from sklearn.utils._metadata_requests import MetadataRouter

# NOTE: The name of a scorer is any `str` here, and not a `ScorerName`: that is what the constraint of these parameters
# is, and it includes the two strings that disable the scoring.
# NOTE: At runtime, the mapping has to be a `dict`. It is a `Mapping` here because a `dict` is invariant in the type of its
# values, so that e.g. a `dict[str, MyScorer]` would be rejected. Its values are documented as callables, but the names of
# scorers are accepted as well.
type _Scoring = str | ScorerCallable | list[str] | tuple[str, ...] | Mapping[str, str | ScorerCallable]
# A scoring after `_convert_to_multiscorer`: a `_MultimetricScorer`, or what was given if that is a plain callable or one
# of the two strings that disable the scoring.
type _Converted = _MultimetricScorer | ScorerCallable | str

# What is logged each time that scores are computed: the id of the run, the start time and estimator name of the run,
# the tasks from the root task down to the one that was scored, the dataset, and the scores by name.
type _LogEntry = tuple[uuid.UUID, dict[str, str], list[dict[str, Any]], Literal["train", "val"], dict[str, Any]]

###

@dataclass
class ScoringMonitorLog:
    run_id: uuid.UUID
    estimator_name: str
    # NOTE: scikit-learn annotates and documents this one as a `datetime.datetime`. But what `ScoringMonitor.get_logs`
    # puts here is the start time of the run as a string, formatted as "UTC%Y-%m-%d-%H:%M:%S.%f".
    timestamp: str
    train_scores: list[dict[str, Any]]
    val_scores: list[dict[str, Any]]

    # NOTE: These two are not fields. They hold the dataframes of the properties below, once those have been used.
    _train_scores_as_pandas: ClassVar[Any] = None
    _val_scores_as_pandas: ClassVar[Any] = None

    # NOTE: These are `pandas.DataFrame`s, hence the `Any`: pandas is not required by scikit-learn.
    @property
    def train_scores_as_pandas(self, /) -> Any: ...
    @property
    def val_scores_as_pandas(self, /) -> Any: ...

def _convert_to_multiscorer(scoring: _Scoring) -> _Converted: ...

# NOTE: The scorers of a converted scoring by name: those of a `_MultimetricScorer`, or else the scoring itself as "score".
def _get_scorers(scoring: _Converted) -> Mapping[str, ScorerCallable | str]: ...

class ScoringMonitor(FitCallback):
    # NOTE: The scorers of the "train" and of the "val" data, after `_convert_to_multiscorer`.
    _scorers: dict[str, _Converted]
    _log: list[_LogEntry]
    _routing_cache: dict[uuid.UUID, MetadataRouter]
    _channel: Channel

    def __init__(self, /, *, scoring_train: _Scoring = "no_train_score", scoring_val: _Scoring = "no_val_score") -> None: ...
    @override
    def _accept_sample_weight(self, /, hook_name: _FitTaskHook) -> bool: ...
    @override
    def teardown(self, /, estimator: Any, context: CallbackContext) -> None: ...
    # NOTE: Like `process_routing`, this does not return an actual `Bunch` if `score_params` is empty.
    def _route_score_params(self, /, root_uuid: uuid.UUID, score_params: Mapping[str, object]) -> Bunch: ...
    @override
    def setup(self, /, estimator: Any, context: CallbackContext) -> None: ...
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
        X_val: Any = None,
        y_val: Any = None,
        **score_params: Any,
    ) -> None: ...
    @override
    def __getstate__(self, /) -> dict[str, Any]: ...
    def __setstate__(self, state: dict[str, Any], /) -> None: ...
    @override
    def get_metadata_routing(self, /) -> MetadataRouter: ...
    @overload
    def get_logs(self, /, select: Literal["most_recent"] = "most_recent", include_lineage: Bool = False) -> ScoringMonitorLog: ...
    @overload
    def get_logs(self, /, select: Literal["all"], include_lineage: Bool = False) -> list[ScoringMonitorLog]: ...
    # NOTE: This method is generated at runtime, from the metadata that `on_fit_task_end` accepts.
    @override
    def set_on_fit_task_end_request(
        self, /, *, X_val: bool | str | None = "$UNCHANGED$", y_val: bool | str | None = "$UNCHANGED$"
    ) -> Self: ...
