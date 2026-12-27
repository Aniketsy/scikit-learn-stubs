import dataclasses
import uuid
from collections.abc import Mapping
from typing import Any, Literal, assert_type

import numpy as np
import optype.numpy as onp

from sklearn._typing import ScorerCallable
from sklearn.base import BaseEstimator
from sklearn.callback import CallbackContext, FitCallback, ScoringMonitor, ScoringMonitorLog
from sklearn.callback._scoring_monitor import _convert_to_multiscorer, _get_scorers
from sklearn.callback._testing.estimators import MaxIterEstimator, MetaEstimator, WhileEstimator
from sklearn.metrics import make_scorer
from sklearn.metrics._scorer import _MultimetricScorer
from sklearn.utils.metadata_routing import MetadataRouter

# a scorer is called with the estimator and the data, and returns a score, or several scores by name
def _score(estimator: BaseEstimator, X: onp.ToFloat2D, y: onp.ToFloat1D) -> float: ...
def _scores(estimator: BaseEstimator, X: onp.ToFloat2D, y: onp.ToFloat1D) -> dict[str, float]: ...

# and it can accept metadata
class _Scorer:
    def __call__(
        self, estimator: BaseEstimator, X: onp.ToFloat2D, y: onp.ToFloat1D, sample_weight: onp.ToFloat1D | None = None
    ) -> float: ...

# unlike a metric
def _metric(y_true: onp.ToFloat1D, y_pred: onp.ToFloat1D) -> float: ...

estimator: BaseEstimator
context: CallbackContext
X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
weights: onp.Array1D[np.float64]

monitor: ScoringMonitor
log: ScoringMonitorLog
scorers: dict[str, _Scorer]
select: Literal["most_recent", "all"]

###
# the scoring

assert_type(ScoringMonitor(scoring_train="accuracy"), ScoringMonitor)
assert_type(ScoringMonitor(scoring_val="neg_mean_squared_error"), ScoringMonitor)
assert_type(ScoringMonitor(scoring_train="r2", scoring_val="r2"), ScoringMonitor)
assert_type(ScoringMonitor(scoring_train="no_train_score", scoring_val="r2"), ScoringMonitor)
# several scores
assert_type(ScoringMonitor(scoring_train=["accuracy", "neg_log_loss"]), ScoringMonitor)
assert_type(ScoringMonitor(scoring_val=("r2", "neg_mean_absolute_error")), ScoringMonitor)
assert_type(ScoringMonitor(scoring_train={"accuracy": _score, "weighted": _Scorer()}), ScoringMonitor)
assert_type(ScoringMonitor(scoring_train={"accuracy": "accuracy", "custom": _score}), ScoringMonitor)
assert_type(ScoringMonitor(scoring_val=scorers), ScoringMonitor)
# scorers
assert_type(ScoringMonitor(scoring_train=_score), ScoringMonitor)
assert_type(ScoringMonitor(scoring_train=_scores, scoring_val=_Scorer()), ScoringMonitor)

# the scoring is passed by keyword
ScoringMonitor("accuracy")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
ScoringMonitor(scoring_train=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ScoringMonitor(scoring_train={"accuracy", "neg_log_loss"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ScoringMonitor(scoring_val=[_score, _scores])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ScoringMonitor(scoring_val=_metric)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ScoringMonitor(scoring_val={"accuracy": _metric})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]
ScoringMonitor(scoring="accuracy")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

# a scoring is turned into a scorer of several scores, unless it is a plain callable or a string that disables it
assert_type(monitor._scorers, dict[str, _MultimetricScorer | ScorerCallable | str])
assert_type(_convert_to_multiscorer("accuracy"), _MultimetricScorer | ScorerCallable | str)
assert_type(_convert_to_multiscorer("no_val_score"), _MultimetricScorer | ScorerCallable | str)
assert_type(_convert_to_multiscorer(["accuracy", "neg_log_loss"]), _MultimetricScorer | ScorerCallable | str)
assert_type(_convert_to_multiscorer({"accuracy": "accuracy", "custom": _score}), _MultimetricScorer | ScorerCallable | str)
assert_type(_convert_to_multiscorer(_score), _MultimetricScorer | ScorerCallable | str)
assert_type(_convert_to_multiscorer(scoring=make_scorer(_metric)), _MultimetricScorer | ScorerCallable | str)
# the scorers of such a scoring by name
assert_type(_get_scorers(monitor._scorers["train"]), Mapping[str, ScorerCallable | str])
assert_type(_get_scorers(_convert_to_multiscorer(["accuracy", "neg_log_loss"])), Mapping[str, ScorerCallable | str])
assert_type(_get_scorers(scoring=_score), Mapping[str, ScorerCallable | str])
assert_type(_get_scorers("no_train_score"), Mapping[str, ScorerCallable | str])

_convert_to_multiscorer()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_convert_to_multiscorer(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_convert_to_multiscorer(_metric)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_convert_to_multiscorer({"accuracy", "neg_log_loss"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_get_scorers()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_get_scorers(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_get_scorers(["accuracy", "neg_log_loss"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_get_scorers(_metric)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# it is a callback that is not propagated to the sub-estimators
callbacks: list[FitCallback] = [monitor]
assert_type(WhileEstimator().set_callbacks(monitor).fit(X, y), WhileEstimator)
assert_type(MetaEstimator(estimator=MaxIterEstimator().set_callbacks(monitor)).fit(X, y), MetaEstimator)

###
# the hooks

assert_type(monitor.setup(estimator, context), None)
assert_type(monitor.teardown(estimator, context), None)
assert_type(monitor.on_fit_task_begin(estimator, context), None)
assert_type(monitor.on_fit_task_end(estimator, context), None)
assert_type(monitor.on_fit_task_end(estimator, context, X=X, y=y, fitted_estimator=estimator), None)
assert_type(monitor.on_fit_task_end(estimator, context, X=X, y=y, fitted_estimator=estimator, X_val=X, y_val=y), None)
# the other metadata is passed on to the scorers
assert_type(monitor.on_fit_task_end(estimator, context, X=X, y=y, fitted_estimator=estimator, sample_weight=weights), None)
assert_type(monitor._accept_sample_weight("on_fit_task_end"), bool)

monitor.on_fit_task_end(estimator, context, X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

# the validation data is requested from the estimator
assert_type(monitor.set_on_fit_task_end_request(X_val=True, y_val=True), ScoringMonitor)
assert_type(monitor.set_on_fit_task_end_request(X_val="X_test", y_val="y_test"), ScoringMonitor)
assert_type(monitor.set_on_fit_task_end_request(y_val=None), ScoringMonitor)
assert_type(monitor.get_metadata_routing(), MetadataRouter)

monitor.set_on_fit_task_end_request(sample_weight=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
monitor.set_on_fit_task_end_request(True, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# get_logs

assert_type(monitor.get_logs(), ScoringMonitorLog)
assert_type(monitor.get_logs("most_recent"), ScoringMonitorLog)
assert_type(monitor.get_logs(select="most_recent", include_lineage=True), ScoringMonitorLog)
assert_type(monitor.get_logs(include_lineage=True), ScoringMonitorLog)
assert_type(monitor.get_logs("all"), list[ScoringMonitorLog])
assert_type(monitor.get_logs(select="all"), list[ScoringMonitorLog])
assert_type(monitor.get_logs("all", True), list[ScoringMonitorLog])
assert_type(monitor.get_logs(select="all", include_lineage=False), list[ScoringMonitorLog])
assert_type(monitor.get_logs(select), ScoringMonitorLog | list[ScoringMonitorLog])
# a flag can also be a boolean of numpy, e.g. the result of `np.any`
assert_type(monitor.get_logs(include_lineage=np.True_), ScoringMonitorLog)
assert_type(monitor.get_logs("all", np.any(y > 0)), list[ScoringMonitorLog])

monitor.get_logs("first")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
monitor.get_logs(select=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
monitor.get_logs(include_lineage="yes")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# but not an integer
monitor.get_logs(include_lineage=1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# ScoringMonitorLog

assert_type(log.run_id, uuid.UUID)
assert_type(log.estimator_name, str)
# the start of the run, as a string
assert_type(log.timestamp, str)
assert_type(log.train_scores, list[dict[str, Any]])
assert_type(log.val_scores, list[dict[str, Any]])
# a `pandas.DataFrame`
assert_type(log.train_scores_as_pandas, Any)
assert_type(log.val_scores_as_pandas, Any)

# the logs of several runs
assert_type([run.estimator_name for run in monitor.get_logs("all")], list[str])
assert_type(monitor.get_logs().val_scores, list[dict[str, Any]])

# it is a dataclass
assert_type(ScoringMonitorLog(uuid.uuid4(), "MaxIterEstimator", "UTC2026-12-24-09:23:27.402301", [], []), ScoringMonitorLog)
assert_type(
    ScoringMonitorLog(
        run_id=log.run_id, estimator_name="Pipeline", timestamp=log.timestamp, train_scores=[{"score": 0.5}], val_scores=[]
    ),
    ScoringMonitorLog,
)
assert_type(dataclasses.replace(log, estimator_name="Pipeline"), ScoringMonitorLog)
assert_type(log == log, bool)

ScoringMonitorLog()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
ScoringMonitorLog(log.run_id, "Pipeline", log.timestamp, [], [], None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
ScoringMonitorLog(log.run_id, "Pipeline", log.timestamp, train_scores={}, val_scores={})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
log.train_scores_as_pandas = None  # type: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]  # pyrefly: ignore[read-only]
