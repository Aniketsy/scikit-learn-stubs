from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, Literal, Protocol, Self, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from sklearn._typing import Bool, Int, ScorerCallable
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import (
    accuracy_score,
    check_scoring,
    f1_score,
    fbeta_score,
    get_scorer,
    get_scorer_names,
    log_loss,
    make_scorer,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.metrics._scorer import (
    _SCORERS,
    _BaseScorer,
    _CurveScorer,
    _MultimetricScorer,
    _PassthroughScorer,
    _Scorer,
    _cached_call,
    _check_multimetric_scoring,
    _get_func_repr_or_name,
    _get_response_method_name,
    _threshold_scores_to_class_labels,
    accuracy_scorer,
    adjusted_mutual_info_scorer,
    adjusted_rand_scorer,
    average_precision_scorer,
    balanced_accuracy_scorer,
    brier_score_loss_scorer,
    completeness_scorer,
    d2_absolute_error_scorer,
    d2_brier_score_scorer,
    d2_log_loss_scorer,
    explained_variance_scorer,
    fowlkes_mallows_scorer,
    homogeneity_scorer,
    matthews_corrcoef_scorer,
    mutual_info_scorer,
    neg_brier_score_scorer,
    neg_log_loss_scorer,
    neg_max_error_scorer,
    neg_mean_absolute_error_scorer,
    neg_mean_absolute_percentage_error_scorer,
    neg_mean_gamma_deviance_scorer,
    neg_mean_poisson_deviance_scorer,
    neg_mean_squared_error_scorer,
    neg_mean_squared_log_error_scorer,
    neg_median_absolute_error_scorer,
    neg_negative_likelihood_ratio_scorer,
    neg_root_mean_squared_error_scorer,
    neg_root_mean_squared_log_error_scorer,
    negative_likelihood_ratio,
    normalized_mutual_info_scorer,
    positive_likelihood_ratio,
    positive_likelihood_ratio_scorer,
    r2_scorer,
    rand_scorer,
    roc_auc_ovo_scorer,
    roc_auc_ovo_weighted_scorer,
    roc_auc_ovr_scorer,
    roc_auc_ovr_weighted_scorer,
    roc_auc_scorer,
    top_k_accuracy_scorer,
    v_measure_scorer,
)
from sklearn.utils._metadata_requests import _MetadataRequester
from sklearn.utils._tags import Tags
from sklearn.utils.metadata_routing import MetadataRequest, MetadataRouter

# the method of the estimator that a scorer uses
type _ResponseMethod = Literal["predict", "predict_proba", "decision_function"]
# what a `_CurveScorer` returns: the score of each threshold, and the thresholds
type _CurveScores = tuple[onp.Array1D[npc.floating | npc.integer], onp.Array1D[npc.floating | npc.integer | np.bool]]

# a classifier, which gets its `score` method from the mixin
class _Classifier(ClassifierMixin, BaseEstimator):
    classes_: onp.Array1D[np.int64]
    def fit(self, /, X: onp.ToFloat2D, y: onp.ToFloat1D) -> Self: ...
    def predict(self, /, X: onp.ToFloat2D) -> onp.Array1D[np.int64]: ...
    def predict_proba(self, /, X: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

# an estimator that has no `score` method
class _Transformer(TransformerMixin, BaseEstimator):
    def fit(self, /, X: onp.ToFloat2D, y: object = None) -> Self: ...
    def transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

# an estimator that does not inherit from `BaseEstimator`, and whose score is a numpy scalar
class _Duck:
    classes_: onp.Array1D[np.int64]
    def __sklearn_tags__(self, /) -> Tags: ...
    def fit(self, /, X: onp.ToFloat2D, y: onp.ToFloat1D) -> Self: ...
    def predict(self, /, X: onp.ToFloat2D) -> onp.Array1D[np.int64]: ...
    def decision_function(self, /, X: onp.ToFloat2D) -> onp.Array1D[np.float64]: ...
    def score(self, /, X: onp.ToFloat2D, y: onp.ToFloat1D) -> np.float64: ...

# not an estimator: it cannot be fitted, and it has no tags
class _Predictor:
    def predict(self, /, X: onp.ToFloat2D) -> onp.Array1D[np.int64]: ...
    def score(self, /, X: onp.ToFloat2D, y: onp.ToFloat1D) -> float: ...

# score functions with a parameter of their own: one returns a numpy scalar, the other one the score of each label
class _ScoreWithBeta(Protocol):
    def __call__(self, y_true: onp.ToFloat1D, y_pred: onp.ToFloat1D, /, *, beta: float) -> np.float64: ...

class _ScoreEachWithLabels(Protocol):
    def __call__(self, y_true: onp.ToFloat1D, y_pred: onp.ToFloat1D, /, *, labels: list[int]) -> onp.Array1D[np.float64]: ...

# a scorer that accepts metadata
class _WeightedScorer(Protocol):
    def __call__(
        self, estimator: BaseEstimator, X: onp.ToFloat2D, y: onp.ToFloat1D, sample_weight: onp.ToFloat1D | None = None
    ) -> float: ...

X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
y_pred: onp.Array1D[np.int64]
y_score: onp.Array1D[np.float64]
weights: onp.Array1D[np.float64]
classes_str: onp.Array1D[np.str_]

clf: _Classifier
transformer: _Transformer
duck: _Duck
predictor: _Predictor
# an estimator that is only known as a `BaseEstimator`, like an item of a list of several estimators is for mypy
any_estimator: BaseEstimator

# score functions, which are called as `score_func(y_true, y_pred)`
score_float: Callable[[onp.ToFloat1D, onp.ToFloat1D], float]
score_float64: Callable[[onp.ToFloat1D, onp.ToFloat1D], np.float64]
score_float32: Callable[[onp.ToFloat1D, onp.ToFloat1D], np.float32]
score_each: Callable[[onp.ToFloat1D, onp.ToFloat1D], onp.Array1D[np.float64]]
score_beta: _ScoreWithBeta
score_each_labels: _ScoreEachWithLabels
score_one_argument: Callable[[onp.ToFloat1D], float]

# scorers, which are called as `scorer(estimator, X, y)`, and return a score or several scores by name
my_scorer: Callable[[BaseEstimator, onp.ToFloat2D, onp.ToFloat1D], float]
my_scores: Callable[[BaseEstimator, onp.ToFloat2D, onp.ToFloat1D], dict[str, float]]
weighted_scorer: _WeightedScorer
scorer_without_y: Callable[[BaseEstimator, onp.ToFloat2D], float]

scorer: _Scorer[float]
multi: _MultimetricScorer
passthrough: _PassthroughScorer
curve: _CurveScorer

# a name that is only known as a `str`, and names that are kept in a variable
scorer_name: str
names: list[str]
scorers_by_name: dict[str, _Scorer[float]]
cache: dict[str, Any]
flag: bool
np_flag: np.bool

###
# make_scorer

assert_type(make_scorer(accuracy_score), _Scorer[float])
assert_type(make_scorer(mean_squared_error, greater_is_better=False), _Scorer[float])
assert_type(make_scorer(log_loss, greater_is_better=False, response_method="predict_proba"), _Scorer[float])
assert_type(make_scorer(roc_auc_score, response_method="predict_proba", multi_class="ovr"), _Scorer[float])
# also for the metrics that can return the score of each output or of each class instead
assert_type(make_scorer(r2_score), _Scorer[float])
assert_type(make_scorer(f1_score), _Scorer[float])
assert_type(make_scorer(f1_score, average="macro"), _Scorer[float])
# the other parameters of the score function are passed by keyword
assert_type(make_scorer(fbeta_score, beta=2), _Scorer[float])
assert_type(make_scorer(score_beta, beta=0.5), _Scorer[float])
assert_type(make_scorer(partial(fbeta_score, beta=2)), _Scorer[float])
# own score functions
assert_type(make_scorer(score_float), _Scorer[float])
assert_type(make_scorer(lambda y_true, y_pred: 0.5), _Scorer[float])
# a `np.float64` is a `float`
assert_type(make_scorer(score_float64), _Scorer[float])
assert_type(make_scorer(score_func=score_float64), _Scorer[float])
# other scores are kept
assert_type(make_scorer(score_float32), _Scorer[np.float32])
assert_type(make_scorer(score_func=score_float32), _Scorer[np.float32])
assert_type(make_scorer(score_each, greater_is_better=False), _Scorer[onp.Array1D[np.float64]])
assert_type(make_scorer(score_each_labels, labels=[0, 1]), _Scorer[onp.Array1D[np.float64]])

# the method of the estimator that gives the predictions
assert_type(make_scorer(accuracy_score, response_method="predict"), _Scorer[float])
assert_type(make_scorer(roc_auc_score, response_method="decision_function"), _Scorer[float])
# several, in order of preference
assert_type(make_scorer(roc_auc_score, response_method=["decision_function", "predict_proba"]), _Scorer[float])
assert_type(make_scorer(roc_auc_score, response_method=("decision_function", "predict_proba")), _Scorer[float])
assert_type(make_scorer(score_float64, response_method=["decision_function", "predict_proba"]), _Scorer[float])
assert_type(make_scorer(score_float32, response_method=("predict_proba", "decision_function")), _Scorer[np.float32])
# a flag can also be a boolean of numpy
assert_type(make_scorer(mean_squared_error, greater_is_better=np_flag), _Scorer[float])
assert_type(make_scorer(score_float64, greater_is_better=np_flag), _Scorer[float])
assert_type(make_scorer(score_float32, greater_is_better=np.False_), _Scorer[np.float32])

make_scorer()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
make_scorer("accuracy")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
make_scorer(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# a score function takes the true and the predicted targets
make_scorer(score_one_argument)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
make_scorer(lambda: 0.5)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
make_scorer(accuracy_score, "predict")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
make_scorer(accuracy_score, response_method="transform")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
make_scorer(accuracy_score, response_method=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
make_scorer(accuracy_score, response_method={"predict", "predict_proba"})  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
make_scorer(accuracy_score, response_method=["predict", "transform"])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
make_scorer(accuracy_score, greater_is_better=0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
make_scorer(score_float32, greater_is_better="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# a scorer

assert_type(scorer(clf, X, y), float)
assert_type(scorer(estimator=clf, X=X, y_true=y), float)
assert_type(scorer(clf, X, y, sample_weight=weights), float)
assert_type(scorer(clf, X, y, sample_weight=None), float)
# an estimator needs tags, but it does not have to be a `BaseEstimator`
assert_type(scorer(duck, X, y), float)
assert_type(scorer(any_estimator, X, y), float)
# a scorer returns what its score function returns
assert_type(make_scorer(score_float32)(clf, X, y), np.float32)
assert_type(make_scorer(score_each)(clf, X, y), onp.Array1D[np.float64])
assert_type(make_scorer(score_float64, greater_is_better=False)(clf, X, y), float)
# metadata is passed by keyword
assert_type(make_scorer(score_beta)(clf, X, y, beta=0.5), float)

scorer()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
scorer(clf, X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
scorer(X, y)  # type: ignore[call-arg, arg-type]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument, bad-argument-type]
scorer(predictor, X, y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scorer(clf, X, y, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the weights are passed by keyword
scorer(clf, X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

# what it was made from
assert_type(scorer._score_func, Callable[..., Any])
assert_type(scorer._sign, int)
assert_type(scorer._kwargs, dict[str, Any])
assert_type(scorer._response_method, _ResponseMethod | list[_ResponseMethod] | tuple[_ResponseMethod, ...])
assert_type(scorer._get_pos_label(), Any)
assert_type(scorer._accept_sample_weight(), bool)
assert_type(scorer._routing_repr(), str)
assert_type(scorer._warn_overlap("The metadata overlaps.", {"sample_weight": weights}), None)
assert_type(scorer._warn_overlap(message="The metadata overlaps.", kwargs={}), None)
assert_type(scorer._score(partial(_cached_call, None), clf, X, y), float)
assert_type(scorer._score(partial(_cached_call, None), duck, X, y), float)
assert_type(scorer._score(method_caller=partial(_cached_call, cache), estimator=clf, X=X, y_true=y), float)
assert_type(scorer._score(partial(_cached_call, None), clf, X, y, sample_weight=weights), float)
assert_type(make_scorer(score_float32)._score(partial(_cached_call, None), clf, X, y), np.float32)

scorer._warn_overlap("The metadata overlaps.")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
scorer._warn_overlap(None, {})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scorer._score(clf, X, y)  # type: ignore[call-arg, arg-type]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument, bad-argument-type]
# the first argument is what gets the predictions
scorer._score(clf, clf, X, y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
scorer._score(partial(_cached_call, None), predictor, X, y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the metadata that it requests
assert_type(scorer.set_score_request(sample_weight=True), _Scorer[float])
assert_type(scorer.set_score_request(sample_weight="weights", groups=None), _Scorer[float])
assert_type(make_scorer(score_float32).set_score_request(sample_weight=False), _Scorer[np.float32])
assert_type(scorer.set_score_request(sample_weight=True)._metadata_request, MetadataRequest)
assert_type(scorer._get_metadata_request(), MetadataRequest)
assert_type(scorer.get_metadata_routing(), MetadataRequest | MetadataRouter)

scorer.set_score_request(True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
scorer.set_score_request(sample_weight=3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the classes
assert_type(_Scorer(accuracy_score, 1, {}), _Scorer[float])
assert_type(_Scorer(score_float32, -1, {"beta": 2}, "predict_proba"), _Scorer[np.float32])
assert_type(_Scorer(score_func=score_float, sign=1, kwargs={}, response_method=("decision_function", "predict")), _Scorer[float])
as_base_scorer: _BaseScorer[float] = scorer
as_requester: _MetadataRequester = scorer
base_scorer: _BaseScorer[float] = _BaseScorer(accuracy_score, 1, {})
other_base_scorer: _BaseScorer[float] = _BaseScorer(score_func=score_beta, sign=-1, kwargs={"beta": 2}, response_method="predict")

_Scorer(accuracy_score)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_Scorer(accuracy_score, 1, {}, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_Scorer(score_one_argument, 1, {})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_Scorer(accuracy_score, "1", {})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_Scorer(accuracy_score, 1, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_BaseScorer(accuracy_score, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_BaseScorer(accuracy_score, 1, {}, "transform")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_BaseScorer("accuracy", 1, {})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_BaseScorer(accuracy_score, "1", {})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_BaseScorer(accuracy_score, 1, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# another kind of score
as_float32_scorer: _BaseScorer[np.float32] = scorer  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]

###
# the scorers of scikit-learn

# for regression
assert_type(explained_variance_scorer, _Scorer[float])
assert_type(r2_scorer, _Scorer[float])
assert_type(neg_max_error_scorer, _Scorer[float])
assert_type(neg_mean_squared_error_scorer, _Scorer[float])
assert_type(neg_mean_squared_log_error_scorer, _Scorer[float])
assert_type(neg_mean_absolute_error_scorer, _Scorer[float])
assert_type(neg_mean_absolute_percentage_error_scorer, _Scorer[float])
assert_type(neg_median_absolute_error_scorer, _Scorer[float])
assert_type(neg_root_mean_squared_error_scorer, _Scorer[float])
assert_type(neg_root_mean_squared_log_error_scorer, _Scorer[float])
assert_type(neg_mean_poisson_deviance_scorer, _Scorer[float])
assert_type(neg_mean_gamma_deviance_scorer, _Scorer[float])
assert_type(d2_absolute_error_scorer, _Scorer[float])
# for classification
assert_type(d2_brier_score_scorer, _Scorer[float])
assert_type(d2_log_loss_scorer, _Scorer[float])
assert_type(accuracy_scorer, _Scorer[float])
assert_type(balanced_accuracy_scorer, _Scorer[float])
assert_type(matthews_corrcoef_scorer, _Scorer[float])
assert_type(positive_likelihood_ratio_scorer, _Scorer[float])
assert_type(neg_negative_likelihood_ratio_scorer, _Scorer[float])
assert_type(top_k_accuracy_scorer, _Scorer[float])
assert_type(roc_auc_scorer, _Scorer[float])
assert_type(average_precision_scorer, _Scorer[float])
assert_type(roc_auc_ovo_scorer, _Scorer[float])
assert_type(roc_auc_ovo_weighted_scorer, _Scorer[float])
assert_type(roc_auc_ovr_scorer, _Scorer[float])
assert_type(roc_auc_ovr_weighted_scorer, _Scorer[float])
assert_type(neg_log_loss_scorer, _Scorer[float])
assert_type(neg_brier_score_scorer, _Scorer[float])
assert_type(brier_score_loss_scorer, _Scorer[float])
# for clustering
assert_type(adjusted_rand_scorer, _Scorer[float])
assert_type(rand_scorer, _Scorer[float])
assert_type(homogeneity_scorer, _Scorer[float])
assert_type(completeness_scorer, _Scorer[float])
assert_type(v_measure_scorer, _Scorer[float])
assert_type(mutual_info_scorer, _Scorer[float])
assert_type(adjusted_mutual_info_scorer, _Scorer[float])
assert_type(normalized_mutual_info_scorer, _Scorer[float])
assert_type(fowlkes_mallows_scorer, _Scorer[float])

assert_type(accuracy_scorer(clf, X, y), float)
assert_type(neg_log_loss_scorer(clf, X, y, sample_weight=weights), float)
assert_type(roc_auc_scorer(duck, X, y), float)
assert_type(r2_scorer(clf, X, y), float)

# by name
assert_type(_SCORERS, dict[str, _Scorer[float]])
assert_type(_SCORERS["neg_mean_squared_error"](clf, X, y), float)
assert_type(_SCORERS[scorer_name], _Scorer[float])
assert_type(get_scorer_names(), list[str])
assert_type(sorted(_SCORERS), list[str])

get_scorer_names("accuracy")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
_SCORERS[0]  # type: ignore[index]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-index]

# the two score functions that are defined next to the scorers
assert_type(positive_likelihood_ratio(y, y_pred), float)
assert_type(positive_likelihood_ratio(y_true=["spam", "ham", "ham"], y_pred=["spam", "ham", "spam"]), float)
assert_type(negative_likelihood_ratio(y_true=y, y_pred=y_pred), float)
assert_type(negative_likelihood_ratio(["spam", "ham", "ham"], ["spam", "ham", "spam"]), float)

positive_likelihood_ratio(y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
positive_likelihood_ratio(y, y_pred, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# the labels of one output
positive_likelihood_ratio([[0, 1], [1, 0]], y_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
positive_likelihood_ratio(y, [[0, 1], [1, 1]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
negative_likelihood_ratio(y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
negative_likelihood_ratio(y, y_pred, 1.0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
negative_likelihood_ratio([[0, 1], [1, 0]], y_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
negative_likelihood_ratio(y, [[0, 1], [1, 1]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
negative_likelihood_ratio(y, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# get_scorer

assert_type(get_scorer("accuracy"), _Scorer[float])
assert_type(get_scorer(scoring="neg_mean_squared_error"), _Scorer[float])
assert_type(get_scorer("roc_auc")(clf, X, y), float)
# the name can be any `str`
assert_type(get_scorer(scorer_name), _Scorer[float])
assert_type([get_scorer(each) for each in get_scorer_names()], list[_Scorer[float]])
# so a name that does not exist is only found when the code runs
assert_type(get_scorer("acuracy"), _Scorer[float])
# a callable is returned as it is
assert_type(get_scorer(my_scorer), Callable[[BaseEstimator, onp.ToFloat2D, onp.ToFloat1D], float])
assert_type(get_scorer(scoring=weighted_scorer), _WeightedScorer)
assert_type(get_scorer(scorer), _Scorer[float])
assert_type(get_scorer(make_scorer(score_float32)), _Scorer[np.float32])
# whatever it is
assert_type(get_scorer(score_float), Callable[[onp.ToFloat1D, onp.ToFloat1D], float])
assert_type(get_scorer(None), None)
assert_type(get_scorer(scoring=None), None)

get_scorer()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
get_scorer(3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
get_scorer(["accuracy", "r2"])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
get_scorer("accuracy", "r2")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
get_scorer(name="accuracy")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###
# check_scoring

# the name of a scorer
assert_type(check_scoring(clf, "accuracy"), _Scorer[float])
assert_type(check_scoring(clf, scoring="neg_log_loss"), _Scorer[float])
assert_type(check_scoring(estimator=clf, scoring="roc_auc_ovr_weighted"), _Scorer[float])
assert_type(check_scoring(clf, "f1_macro")(clf, X, y), float)
# the estimator is not needed for it
assert_type(check_scoring(scoring="r2"), _Scorer[float])
assert_type(check_scoring(None, "neg_root_mean_squared_error"), _Scorer[float])
# and does not need a `score` method
assert_type(check_scoring(transformer, "accuracy"), _Scorer[float])
assert_type(check_scoring(duck, scoring="jaccard"), _Scorer[float])
assert_type(check_scoring(any_estimator, "accuracy"), _Scorer[float])
assert_type(check_scoring(any_estimator, scoring="balanced_accuracy"), _Scorer[float])
# the flags have no effect on it, and can be booleans of numpy
assert_type(check_scoring(clf, "accuracy", allow_none=True, raise_exc=False), _Scorer[float])
assert_type(check_scoring(clf, "accuracy", allow_none=np_flag, raise_exc=np_flag), _Scorer[float])
assert_type(check_scoring(scoring="accuracy", allow_none=flag, raise_exc=flag), _Scorer[float])
assert_type(check_scoring(scoring="accuracy", allow_none=np_flag, raise_exc=np_flag), _Scorer[float])

# several scores
assert_type(check_scoring(clf, ["accuracy", "f1"]), _MultimetricScorer)
assert_type(check_scoring(clf, ("accuracy", "f1")), _MultimetricScorer)
assert_type(check_scoring(clf, {"accuracy", "f1"}), _MultimetricScorer)
assert_type(check_scoring(clf, {"accuracy": "accuracy", "custom": my_scorer}), _MultimetricScorer)
assert_type(check_scoring(clf, scoring=["precision_macro", "recall_macro"]), _MultimetricScorer)
assert_type(check_scoring(clf, scoring=("precision_macro", "recall_macro")), _MultimetricScorer)
assert_type(check_scoring(clf, scoring={"precision_macro", "recall_macro"}), _MultimetricScorer)
assert_type(check_scoring(clf, scoring={"f2": make_scorer(fbeta_score, beta=2), "weighted": weighted_scorer}), _MultimetricScorer)
# also without an estimator
assert_type(check_scoring(scoring=["r2", "neg_max_error"]), _MultimetricScorer)
assert_type(check_scoring(scoring=("r2", "neg_max_error")), _MultimetricScorer)
assert_type(check_scoring(scoring={"r2", "neg_max_error"}), _MultimetricScorer)
assert_type(check_scoring(scoring={"r2": "r2", "custom": my_scorer}), _MultimetricScorer)
assert_type(check_scoring(None, ["r2"]), _MultimetricScorer)
assert_type(check_scoring(any_estimator, ["accuracy"]), _MultimetricScorer)
# the names can be kept in a variable, like in the user guide
assert_type(check_scoring(clf, scoring=names), _MultimetricScorer)
assert_type(check_scoring(clf, names), _MultimetricScorer)
assert_type(check_scoring(clf, scoring=scorers_by_name), _MultimetricScorer)
assert_type(check_scoring(clf, scoring=get_scorer_names()), _MultimetricScorer)
# a failing scorer gives its traceback instead of raising
assert_type(check_scoring(clf, ["accuracy", "roc_auc"], raise_exc=False), _MultimetricScorer)
assert_type(check_scoring(clf, ["accuracy", "roc_auc"], allow_none=np_flag, raise_exc=np_flag), _MultimetricScorer)
assert_type(check_scoring(scoring=["accuracy"], allow_none=True, raise_exc=flag), _MultimetricScorer)
assert_type(check_scoring(scoring=["accuracy"], allow_none=np_flag, raise_exc=np_flag), _MultimetricScorer)

# a scorer is returned as it is
assert_type(check_scoring(clf, my_scorer), Callable[[BaseEstimator, onp.ToFloat2D, onp.ToFloat1D], float])
assert_type(check_scoring(clf, scoring=weighted_scorer), _WeightedScorer)
assert_type(check_scoring(clf, scoring=my_scores), Callable[[BaseEstimator, onp.ToFloat2D, onp.ToFloat1D], dict[str, float]])
assert_type(check_scoring(clf, scorer), _Scorer[float])
assert_type(check_scoring(clf, scoring=make_scorer(score_float32)), _Scorer[np.float32])
assert_type(check_scoring(scoring=my_scorer), Callable[[BaseEstimator, onp.ToFloat2D, onp.ToFloat1D], float])
assert_type(check_scoring(None, weighted_scorer), _WeightedScorer)
assert_type(check_scoring(any_estimator, scorer, allow_none=flag, raise_exc=flag), _Scorer[float])
assert_type(check_scoring(any_estimator, scorer, allow_none=np_flag, raise_exc=np_flag), _Scorer[float])
assert_type(check_scoring(scoring=scorer, allow_none=flag, raise_exc=flag), _Scorer[float])
assert_type(check_scoring(scoring=scorer, allow_none=np_flag, raise_exc=np_flag), _Scorer[float])

# without a scoring, the scorer is the `score` method of the estimator
assert_type(check_scoring(clf), _PassthroughScorer)
assert_type(check_scoring(clf, None), _PassthroughScorer)
assert_type(check_scoring(estimator=clf, scoring=None), _PassthroughScorer)
assert_type(check_scoring(duck), _PassthroughScorer)
assert_type(check_scoring(any_estimator), _PassthroughScorer)
assert_type(check_scoring(clf, allow_none=False, raise_exc=np_flag), _PassthroughScorer)
assert_type(check_scoring(clf)(clf, X, y), float)
# an estimator that has none is not rejected, and raises
assert_type(check_scoring(transformer), _PassthroughScorer)
# unless `None` is allowed
assert_type(check_scoring(transformer, allow_none=True), _PassthroughScorer | None)
assert_type(check_scoring(clf, allow_none=True), _PassthroughScorer | None)
assert_type(check_scoring(clf, None, allow_none=True, raise_exc=np_flag), _PassthroughScorer | None)
assert_type(check_scoring(clf, allow_none=flag), _PassthroughScorer | None)
assert_type(check_scoring(clf, allow_none=np_flag), _PassthroughScorer | None)
# and without an estimator there is no scorer
assert_type(check_scoring(allow_none=True), None)
assert_type(check_scoring(None, allow_none=True), None)
assert_type(check_scoring(None, None, allow_none=True, raise_exc=np_flag), None)

# nothing to score with
check_scoring()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_scoring(None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_scoring(None, None, allow_none=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# a name that does not exist
check_scoring(clf, "acuracy")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, scoring="mean_squared_error")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# a name that is only known as a `str`: `get_scorer` accepts it
check_scoring(clf, scoring=scorer_name)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# a metric is not a scorer
check_scoring(clf, accuracy_score)  # type: ignore[type-var]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, scoring=score_float)  # type: ignore[type-var]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, {"accuracy": accuracy_score})  # type: ignore[dict-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# a scorer is called with the estimator, the data and the targets
check_scoring(clf, scoring=scorer_without_y)  # type: ignore[type-var]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, 3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, scoring=["accuracy", my_scorer])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, scoring=[my_scorer, weighted_scorer])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, {1: "accuracy"})  # type: ignore[dict-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, frozenset({"accuracy", "f1"}))  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# not an estimator
check_scoring(predictor, "accuracy")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(X, scoring="accuracy")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring("classifier", ["accuracy"])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(predictor)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_scoring(predictor, scoring=["accuracy"])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(predictor, my_scorer)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(predictor, scoring=my_scorer)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the flags are passed by keyword
check_scoring(clf, "accuracy", True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, ["accuracy"], True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, my_scorer, True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# and are booleans, with each kind of scoring
check_scoring(clf, "accuracy", allow_none=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, "accuracy", raise_exc=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(scoring="accuracy", allow_none=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(scoring="accuracy", raise_exc=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, ["accuracy"], allow_none=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, ["accuracy"], raise_exc=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(scoring=["accuracy"], allow_none=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(scoring=["accuracy"], raise_exc=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, my_scorer, allow_none=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, my_scorer, raise_exc=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(scoring=my_scorer, allow_none=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(scoring=my_scorer, raise_exc=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, raise_exc=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(allow_none=True, raise_exc=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_scoring(clf, allow_none=flag, raise_exc=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

# the scorers of several scores by name
assert_type(_check_multimetric_scoring(clf, ["accuracy", "f1"]), dict[str, ScorerCallable])
assert_type(_check_multimetric_scoring(clf, ("accuracy", "f1")), dict[str, ScorerCallable])
assert_type(_check_multimetric_scoring(clf, {"accuracy", "f1"}), dict[str, ScorerCallable])
assert_type(_check_multimetric_scoring(estimator=None, scoring={"custom": my_scorer}), dict[str, ScorerCallable])
assert_type(_check_multimetric_scoring(any_estimator, names)["accuracy"](clf, X, y), object)

_check_multimetric_scoring(clf)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_multimetric_scoring(clf, "accuracy")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_multimetric_scoring(clf, my_scorer)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_multimetric_scoring(clf, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_multimetric_scoring(predictor, ["accuracy"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the scorer of several scores

assert_type(multi(clf, X, y), dict[str, Any])
assert_type(multi(clf, X, y, sample_weight=weights), dict[str, Any])
assert_type(multi(estimator=clf, X=X, y_true=y), dict[str, Any])
assert_type(check_scoring(clf, ["accuracy", "f1"])(clf, X, y)["f1"], Any)
assert_type(multi._scorers, Mapping[str, ScorerCallable])
assert_type(multi._raise_exc, Bool)
assert_type(multi._accept_sample_weight(), bool)
assert_type(multi._use_cache(clf), bool)
assert_type(multi._use_cache(estimator=duck), bool)
assert_type(multi.get_metadata_routing(), MetadataRouter)

assert_type(_MultimetricScorer(scorers={"accuracy": scorer}), _MultimetricScorer)
assert_type(_MultimetricScorer(scorers={"custom": my_scorer, "weighted": weighted_scorer}, raise_exc=False), _MultimetricScorer)
assert_type(_MultimetricScorer(scorers=scorers_by_name, raise_exc=np_flag), _MultimetricScorer)

multi()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
multi._use_cache()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_MultimetricScorer()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_MultimetricScorer({"accuracy": scorer})  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
_MultimetricScorer(scorers=["accuracy", "f1"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_MultimetricScorer(scorers={"accuracy": "accuracy"})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]
_MultimetricScorer(scorers={"accuracy": accuracy_score})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]
_MultimetricScorer(scorers={"accuracy": scorer}, raise_exc=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# it has no metadata requests of its own
multi_as_requester: _MetadataRequester = multi  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
multi.set_score_request(sample_weight=True)  # type: ignore[attr-defined]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # pyrefly: ignore[missing-attribute]

###
# the scorer that calls the `score` method

assert_type(passthrough(clf, X, y), float)
assert_type(passthrough(clf, X, y, sample_weight=weights), float)
assert_type(passthrough(estimator=clf, X=X, y=y), float)
# it returns what the `score` of the estimator that it is called with returns
assert_type(passthrough(duck, X, y), np.float64)
assert_type(passthrough(predictor, X, y), float)
# which is not known for a `BaseEstimator`
assert_type(passthrough(any_estimator, X, y), Any)
assert_type(passthrough(estimator=any_estimator, X=X, y=y, sample_weight=weights), Any)
# an estimator that has none is not rejected, and raises
assert_type(passthrough(transformer, X, y), Any)
assert_type(passthrough._estimator, Any)
assert_type(passthrough._routing_repr(), str)
assert_type(passthrough._accept_sample_weight(), bool)
assert_type(passthrough.get_metadata_routing(), MetadataRequest | MetadataRouter)
assert_type(_PassthroughScorer(clf), _PassthroughScorer)
assert_type(_PassthroughScorer(estimator=duck), _PassthroughScorer)
passthrough_as_requester: _MetadataRequester = passthrough

passthrough()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
passthrough(X, X, y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
passthrough("classifier", X, y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_PassthroughScorer()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_PassthroughScorer(clf, duck)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
# it is not made by `make_scorer`
passthrough_as_base_scorer: _BaseScorer[float] = passthrough  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]

###
# the scorer of each threshold

assert_type(curve(clf, X, y), _CurveScores)
assert_type(curve(clf, X, y, sample_weight=weights), _CurveScores)
assert_type(curve._score(partial(_cached_call, None), clf, X, y), _CurveScores)
assert_type(curve._score(partial(_cached_call, None), estimator=duck, X=X, y_true=y), _CurveScores)
assert_type(curve._score(partial(_cached_call, None), clf, X, y, sample_weight=weights), _CurveScores)
assert_type(curve._thresholds, Int | onp.ToFloat1D)
assert_type(curve._sign, int)
assert_type(curve._metadata_request, MetadataRequest)

# the number of thresholds, or the thresholds
assert_type(_CurveScorer(accuracy_score, 1, {}, 5, "predict_proba"), _CurveScorer)
assert_type(_CurveScorer(accuracy_score, 1, {}, np.int64(5), "predict_proba"), _CurveScorer)
assert_type(_CurveScorer(accuracy_score, 1, {}, [0.25, 0.5, 0.75], "predict_proba"), _CurveScorer)
assert_type(_CurveScorer(accuracy_score, 1, {}, y_score, ["decision_function", "predict_proba"]), _CurveScorer)
assert_type(
    _CurveScorer(score_func=f1_score, sign=-1, kwargs={"pos_label": 1}, thresholds=3, response_method="predict_proba"),
    _CurveScorer,
)
assert_type(_CurveScorer(score_float32, 1, {}, 3, ("predict_proba",)), _CurveScorer)
# from a scorer
assert_type(_CurveScorer.from_scorer(scorer, "predict_proba", 10), _CurveScorer)
assert_type(_CurveScorer.from_scorer(scorer=scorer, response_method="predict_proba", thresholds=[0.25, 0.5]), _CurveScorer)
assert_type(_CurveScorer.from_scorer(curve, ["decision_function", "predict_proba"], y_score), _CurveScorer)
assert_type(_CurveScorer.from_scorer(make_scorer(score_float32), "predict_proba", 3)(clf, X, y), _CurveScores)
curve_as_base_scorer: _BaseScorer[_CurveScores] = curve
curve_as_requester: _MetadataRequester = curve

_CurveScorer(accuracy_score, 1, {})  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_CurveScorer(accuracy_score, 1, {}, 5)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_CurveScorer(accuracy_score, 1, {}, 0.5, "predict_proba")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_CurveScorer(accuracy_score, 1, {}, "auto", "predict_proba")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_CurveScorer(accuracy_score, 1, {}, 5, "transform")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_CurveScorer(accuracy_score, "1", {}, 5, "predict_proba")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_CurveScorer(accuracy_score, 1, None, 5, "predict_proba")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the score of a threshold is a number
_CurveScorer(score_each, 1, {}, 5, "predict_proba")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_CurveScorer(score_one_argument, 1, {}, 5, "predict_proba")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_CurveScorer.from_scorer(scorer, "predict_proba")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_CurveScorer.from_scorer(passthrough, "predict_proba", 5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_CurveScorer.from_scorer(accuracy_score, "predict_proba", 5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_CurveScorer.from_scorer(scorer, "predict_proba", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_CurveScorer.from_scorer(scorer, "transform", 5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
curve._score(clf, X, y)  # type: ignore[call-arg, arg-type]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument, bad-argument-type]
# the first argument is what gets the predictions
curve._score(clf, clf, X, y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# it does not return a score
curve_as_float_scorer: _BaseScorer[float] = curve  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]

# the labels of the scores that reach a threshold: they have the dtype of the classes
assert_type(_threshold_scores_to_class_labels(y_score, 0.5, clf.classes_, 1), onp.Array1D[np.int64])
assert_type(_threshold_scores_to_class_labels(y_score, np.float32(0.5), clf.classes_, None), onp.Array1D[np.int64])
assert_type(_threshold_scores_to_class_labels(y_score, 0.5, classes_str, "spam"), onp.Array1D[np.str_])
assert_type(
    _threshold_scores_to_class_labels(y_score=y_score, threshold=0, classes=classes_str, pos_label=None), onp.Array1D[np.str_]
)

_threshold_scores_to_class_labels(y_score, 0.5, clf.classes_)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_threshold_scores_to_class_labels(y_score, 0.5, [0, 1], 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_threshold_scores_to_class_labels([0.25, 0.75], 0.5, clf.classes_, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_threshold_scores_to_class_labels(y_score, "0.5", clf.classes_, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_threshold_scores_to_class_labels(y_score, 0.5, classes_str, {"spam"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the helpers

# the predictions of an estimator, which a scorer of several scores computes only once
assert_type(_cached_call(None, clf, "predict", X), Any)
assert_type(_cached_call(cache, clf, "predict_proba", X), Any)
assert_type(_cached_call(None, duck, ["decision_function", "predict"], X), Any)
assert_type(_cached_call(None, clf, ("predict_proba", "predict"), X, pos_label=1), Any)
assert_type(_cached_call(cache=None, estimator=any_estimator, response_method="predict", X=X), Any)

_cached_call(None, clf)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_cached_call(None, predictor, "predict", X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_cached_call(["predict"], clf, "predict", X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_cached_call(None, clf, 3, X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_get_func_repr_or_name(accuracy_score), str)
assert_type(_get_func_repr_or_name(partial(fbeta_score, beta=2)), str)
assert_type(_get_func_repr_or_name(func=score_float), str)
assert_type(_get_response_method_name(clf.predict), str)
assert_type(_get_response_method_name(partial(clf.predict_proba)), str)
assert_type(_get_response_method_name(response_method=duck.predict), str)

_get_func_repr_or_name()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_get_func_repr_or_name("accuracy_score")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_get_response_method_name()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_get_response_method_name("predict")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
