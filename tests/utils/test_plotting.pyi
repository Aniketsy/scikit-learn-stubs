from collections.abc import Callable, Mapping
from typing import Any, Self, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sklearn._typing import Label
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils import Tags
from sklearn.utils._plotting import (
    _BinaryClassifierCurveDisplayMixin,
    _check_param_lengths,
    _convert_to_list_leaving_none,
    _deprecate_estimator_name,
    _despine,
    _interval_max_min_ratio,
    _validate_score_name,
    _validate_style_kwargs,
)

# a classifier
class _Classifier(ClassifierMixin, BaseEstimator):
    classes_: onp.Array1D[np.int64]
    def fit(self, /, X: onp.ToFloat2D, y: onp.ToFloat1D) -> Self: ...
    def predict_proba(self, /, X: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...
    def decision_function(self, /, X: onp.ToFloat2D) -> onp.Array1D[np.float64]: ...

# a classifier of texts, which does not inherit from `BaseEstimator`
class _TextClassifier:
    classes_: onp.Array1D[np.str_]
    def __sklearn_tags__(self, /) -> Tags: ...
    def fit(self, /, X: list[str], y: list[str]) -> Self: ...
    def predict_proba(self, /, X: list[str]) -> onp.Array2D[np.float64]: ...

X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
y_score: onp.Array1D[np.float64]
weights: onp.Array1D[np.float64]
clf: _Classifier
# the same for data that is not numeric
texts: list[str]
spam_or_ham: list[str]
text_clf: _TextClassifier
# what `cross_validate` returns
cv_results: dict[str, Any]
# any other mapping works as well
text_cv_results: Mapping[str, object]
score_func: Callable[[onp.ToFloat1D, onp.ToFloat1D], float]

ax: Axes
figure: Figure
# arguments for matplotlib that are kept in a variable
style: Mapping[str, str]
styles: list[dict[str, str]]
np_flag: np.bool
pair: tuple[int, str]
legend_metric: Mapping[str, list[float]]

mixin: _BinaryClassifierCurveDisplayMixin

###
# the base class of the displays that plot the curves of a binary classifier

assert_type(mixin._validate_plot_params(), tuple[Axes, Figure, str | list[str] | None])
assert_type(mixin._validate_plot_params(ax=None, name=None), tuple[Axes, Figure, str | list[str] | None])
assert_type(mixin._validate_plot_params(ax=ax, name="my model"), tuple[Axes, Figure, str | list[str] | None])
assert_type(mixin._validate_plot_params(name=["a", "b"]), tuple[Axes, Figure, str | list[str] | None])

mixin._validate_plot_params(ax)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
mixin._validate_plot_params(ax=figure)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_plot_params(name=3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(
    _BinaryClassifierCurveDisplayMixin._validate_and_get_response_values(clf, X, y), tuple[onp.Array1D[npc.floating], Label, str]
)
assert_type(mixin._validate_and_get_response_values(clf, X, y, response_method="auto", pos_label=None, name=None)[1], Label)
assert_type(mixin._validate_and_get_response_values(clf, X, y, response_method="decision_function", pos_label=1)[2], str)
assert_type(
    mixin._validate_and_get_response_values(
        estimator=text_clf, X=texts, y=spam_or_ham, response_method="predict_proba", pos_label="spam", name="my model"
    )[2],
    str,
)

mixin._validate_and_get_response_values(clf, X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
mixin._validate_and_get_response_values(clf, X, y, "auto")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
mixin._validate_and_get_response_values("clf", X, y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_and_get_response_values(clf, X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_and_get_response_values(clf, X, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_and_get_response_values(clf, X, y, response_method="predict")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_and_get_response_values(clf, X, y, pos_label=[1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_and_get_response_values(clf, X, y, name=["a", "b"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_BinaryClassifierCurveDisplayMixin._validate_from_predictions_params(y, y_score), tuple[Label, str])
assert_type(mixin._validate_from_predictions_params(y, y_score, sample_weight=None, pos_label=None, name=None), tuple[Label, str])
assert_type(mixin._validate_from_predictions_params([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], pos_label=1), tuple[Label, str])
assert_type(
    mixin._validate_from_predictions_params(
        y_true=spam_or_ham, y_pred=y_score, sample_weight=weights, pos_label="spam", name="my model"
    ),
    tuple[Label, str],
)

mixin._validate_from_predictions_params(y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
mixin._validate_from_predictions_params(y, y_score, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
mixin._validate_from_predictions_params(None, y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_from_predictions_params([[0, 1], [1, 0]], y_score)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_from_predictions_params(y, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_from_predictions_params(y, [[0.9, 0.1], [0.2, 0.8]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_from_predictions_params([0, 1], ["low", "high"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_from_predictions_params(y, y_score, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_from_predictions_params(y, y_score, pos_label=[1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_from_predictions_params(y, y_score, name=["a", "b"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_BinaryClassifierCurveDisplayMixin._validate_from_cv_results_params(cv_results, X, y, sample_weight=None), None)
assert_type(
    mixin._validate_from_cv_results_params(cv_results=text_cv_results, X=texts, y=spam_or_ham, sample_weight=weights), None
)

mixin._validate_from_cv_results_params(cv_results, X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
mixin._validate_from_cv_results_params(cv_results, X, sample_weight=None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
mixin._validate_from_cv_results_params(cv_results, X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
mixin._validate_from_cv_results_params([cv_results], X, y, sample_weight=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_from_cv_results_params(cv_results, X, None, sample_weight=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_from_cv_results_params(cv_results, X, [[0, 1], [1, 0]], sample_weight=None)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_from_cv_results_params(cv_results, X, y, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(
    _BinaryClassifierCurveDisplayMixin._get_legend_metric(None, 1, None), tuple[list[float] | list[None] | None, dict[str, Any]]
)
assert_type(mixin._get_legend_metric(style, 2, [0.9, 0.8])[1], dict[str, Any])
assert_type(mixin._get_legend_metric(curve_kwargs=styles, n_curves=2, metric=None)[0], list[float] | list[None] | None)

mixin._get_legend_metric(None, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
mixin._get_legend_metric("red", 1, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._get_legend_metric(None, "1", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._get_legend_metric(None, 1, 0.9)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_BinaryClassifierCurveDisplayMixin._get_legend_label(0.9, "my model", "AUC"), str | None)
assert_type(mixin._get_legend_label(curve_legend_metric=None, curve_name=None, legend_metric_name="AUC"), str | None)

mixin._get_legend_label(None, None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
mixin._get_legend_label("0.9", None, "AUC")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._get_legend_label(None, ["a", "b"], "AUC")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._get_legend_label(None, None, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(
    _BinaryClassifierCurveDisplayMixin._validate_curve_kwargs(1, None, {"metric": [0.9]}, "AUC", None), list[dict[str, Any]]
)
assert_type(mixin._validate_curve_kwargs(2, "my model", {"mean": 0.9, "std": 0.1}, "AUC", style), list[dict[str, Any]])
assert_type(mixin._validate_curve_kwargs(1, "my model", legend_metric, "AUC", None), list[dict[str, Any]])
assert_type(
    mixin._validate_curve_kwargs(2, ["a", "b"], {"metric": [0.9, 0.8]}, "AUC", styles, {"alpha": 1}, {"alpha": 0.5}),
    list[dict[str, Any]],
)
assert_type(
    mixin._validate_curve_kwargs(1, None, {"metric": [None]}, "AUC", None, None, None, "1.11", color="red", lw=2),
    list[dict[str, Any]],
)
assert_type(
    mixin._validate_curve_kwargs(
        n_curves=1,
        name=None,
        legend_metric={"metric": [None]},
        legend_metric_name="AUC",
        curve_kwargs=None,
        default_curve_kwargs={"color": "red"},
        default_multi_curve_kwargs=style,
        removed_version="1.11",
    ),
    list[dict[str, Any]],
)

mixin._validate_curve_kwargs(1, None, {"metric": [0.9]}, "AUC")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
mixin._validate_curve_kwargs("1", None, {"metric": [0.9]}, "AUC", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_curve_kwargs(1, 3, {"metric": [0.9]}, "AUC", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_curve_kwargs(1, None, [0.9], "AUC", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_curve_kwargs(1, None, {"metric": [0.9]}, None, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_curve_kwargs(1, None, {"metric": [0.9]}, "AUC", "red")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_curve_kwargs(1, None, {"metric": [0.9]}, "AUC", None, [{"color": "red"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_curve_kwargs(1, None, {"metric": [0.9]}, "AUC", None, None, [{"color": "red"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mixin._validate_curve_kwargs(1, None, {"metric": [0.9]}, "AUC", None, None, None, 1.11)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# _validate_score_name

assert_type(_validate_score_name(None, None, negate_score=False), str)
assert_type(_validate_score_name("my score", "accuracy", True), str)
assert_type(_validate_score_name(score_name=None, scoring="neg_mean_absolute_error", negate_score=np_flag), str)
assert_type(_validate_score_name(None, score_func, negate_score=False), str)

_validate_score_name(None, None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_validate_score_name(3, None, negate_score=False)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_validate_score_name(None, 3, negate_score=False)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_validate_score_name(None, None, negate_score=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# _interval_max_min_ratio

assert_type(_interval_max_min_ratio([1, 2, 5]), npc.floating)
assert_type(_interval_max_min_ratio(data=y_score), npc.floating)

_interval_max_min_ratio()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_interval_max_min_ratio(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_interval_max_min_ratio([[1, 2], [3, 5]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_interval_max_min_ratio(["a", "b"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# _validate_style_kwargs

assert_type(_validate_style_kwargs({"color": "blue", "alpha": 0.5}, {"c": "red", "lw": 2}), dict[str, Any])
assert_type(_validate_style_kwargs(default_style_kwargs={}, user_style_kwargs=style), dict[str, Any])

_validate_style_kwargs({"color": "blue"})  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_validate_style_kwargs(None, {})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_validate_style_kwargs({}, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the defaults are copied, which only a `dict` has a method for
_validate_style_kwargs(style, {})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# _despine

assert_type(_despine(ax), None)
assert_type(_despine(ax=ax), None)

_despine()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_despine(figure)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# _deprecate_estimator_name

assert_type(_deprecate_estimator_name("deprecated", "my model", "1.10"), str | None)
assert_type(_deprecate_estimator_name(estimator_name="my model", name=None, version="1.10"), str | None)
assert_type(_deprecate_estimator_name(None, None, "1.10"), str | None)

_deprecate_estimator_name("my model", None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_deprecate_estimator_name(3, None, "1.10")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_deprecate_estimator_name("deprecated", 3, "1.10")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_deprecate_estimator_name("deprecated", None, 1.10)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# _convert_to_list_leaving_none

assert_type(_convert_to_list_leaving_none(None), None)
assert_type(_convert_to_list_leaving_none("my model"), list[str])
assert_type(_convert_to_list_leaving_none(param=0.9), list[float])
assert_type(_convert_to_list_leaving_none(y_score), list[onp.Array1D[np.float64]])
# a list is returned as it is, a tuple becomes the one item of a list
assert_type(_convert_to_list_leaving_none(texts), list[str])
assert_type(_convert_to_list_leaving_none(pair), list[tuple[int, str]])

_convert_to_list_leaving_none()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###
# _check_param_lengths

assert_type(_check_param_lengths({"fpr": [y_score]}, {"roc_auc": [0.9], "name": None}, "RocCurveDisplay"), None)
assert_type(_check_param_lengths(required={}, optional={}, class_name="RocCurveDisplay"), None)

_check_param_lengths({}, {})  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_param_lengths({"fpr": None}, {}, "RocCurveDisplay")  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]
_check_param_lengths({}, {"roc_auc": 0.9}, "RocCurveDisplay")  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]
_check_param_lengths({}, {}, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
