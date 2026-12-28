from collections.abc import Mapping
from typing import Any, Self, assert_type

import numpy as np
import optype.numpy as onp
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sklearn._typing import Label
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import RocCurveDisplay, auc, roc_curve
from sklearn.metrics._plot.roc_curve import _MultiFoldRocCurveDisplay
from sklearn.utils import Tags

# the false or the true positive rates of a curve
type _Curve = onp.Array1D[np.float64]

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

fpr: _Curve
tpr: _Curve
fpr_32: onp.Array1D[np.float32]
steps: onp.Array1D[np.int64]

ax: Axes
figure: Figure
# arguments for matplotlib that are kept in a variable
style: Mapping[str, str]
styles: list[dict[str, str]]
np_flag: np.bool

# a display of one curve, and one with a curve for each fold
display: RocCurveDisplay
folds: _MultiFoldRocCurveDisplay

###
# the constructor

# as in the example of the documentation
example_fpr, example_tpr, thresholds = roc_curve(y, y_score)
example_roc_auc = auc(example_fpr, example_tpr)
assert_type(RocCurveDisplay(fpr=example_fpr, tpr=example_tpr, roc_auc=example_roc_auc, name="example estimator"), RocCurveDisplay)

# one curve
assert_type(RocCurveDisplay(fpr=fpr, tpr=tpr), RocCurveDisplay)
assert_type(RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=None, name=None, pos_label=None), RocCurveDisplay)
assert_type(RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=0.9, name="my model", pos_label="spam"), RocCurveDisplay)
assert_type(RocCurveDisplay(fpr=fpr_32, tpr=steps, pos_label=1), RocCurveDisplay)
assert_type(RocCurveDisplay(fpr=steps, tpr=fpr_32), RocCurveDisplay)
# several curves
assert_type(RocCurveDisplay(fpr=[fpr, fpr], tpr=[tpr, tpr]), RocCurveDisplay)
assert_type(RocCurveDisplay(fpr=[fpr, fpr], tpr=[tpr, tpr], roc_auc=None, name=None, pos_label=None), RocCurveDisplay)
assert_type(RocCurveDisplay(fpr=[fpr, fpr], tpr=[tpr, tpr], roc_auc=[0.9, 0.8], name=["a", "b"], pos_label=1), RocCurveDisplay)
# with one name for all of them
assert_type(RocCurveDisplay(fpr=[fpr, fpr], tpr=[tpr, tpr], name="my model", pos_label="spam"), RocCurveDisplay)

RocCurveDisplay(fpr=fpr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(tpr=tpr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr, tpr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=[fpr, fpr])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(tpr=[tpr, tpr])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay([fpr, fpr], [tpr, tpr])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=None, tpr=tpr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# an array holds the values of one curve, so it has one dimension
RocCurveDisplay(fpr=X, tpr=X)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# a list is taken for several curves, so the rates of one curve have to be an array
RocCurveDisplay(fpr=[0.0, 0.5, 1.0], tpr=tpr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=fpr, tpr=[0.0, 0.5, 1.0])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=[0.0, 0.5, 1.0], tpr=[0.0, 0.5, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=[0.0, 0.5, 1.0], tpr=[tpr, tpr, tpr])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=[fpr, fpr, fpr], tpr=[0.0, 0.5, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=[fpr, fpr], tpr=tpr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=fpr, tpr=[tpr, tpr])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=(fpr, fpr), tpr=[tpr, tpr])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=[fpr, fpr], tpr=(tpr, tpr))  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# an area and a name for each of the curves
RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=[0.9, 0.8])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=fpr, tpr=tpr, name=["a", "b"])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=[fpr, fpr], tpr=[tpr, tpr], roc_auc=0.9)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=[fpr, fpr], tpr=[tpr, tpr], name=("a", "b"))  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=fpr, tpr=tpr, pos_label=[1])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
RocCurveDisplay(fpr=[fpr, fpr], tpr=[tpr, tpr], pos_label=[1, 1])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the old name of `name`
RocCurveDisplay(fpr=fpr, tpr=tpr, estimator_name="my model")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###
# the attributes

assert_type(display.fpr, _Curve | Any)
assert_type(display.tpr, _Curve | Any)
assert_type(display.roc_auc, float | Any)
assert_type(display.name, str | Any)
assert_type(display.pos_label, Label | None)
assert_type(display.line_, Line2D | Any)
assert_type(display.chance_level_, Line2D | None)
assert_type(display.ax_, Axes)
assert_type(display.figure_, Figure)

# they can be used as what they are for one curve,
line: Line2D = display.line_
area: float = display.roc_auc
# and a mistake is found
display.line_.set_colour("red")  # type: ignore[union-attr]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # pyrefly: ignore[missing-attribute]
display.line_[0]  # type: ignore[index]  # pyright: ignore[reportIndexIssue]  # pyrefly: ignore[bad-index]
no_area: str = display.roc_auc  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
# for the displays that are created by hand, it can be checked if there is a value
assert_type(display.roc_auc is None, bool)
assert_type(display.name is None, bool)
# the chance level is only there if it was asked for
display.chance_level_.set_color("red")  # type: ignore[union-attr]  # pyright: ignore[reportOptionalMemberAccess]  # pyrefly: ignore[missing-attribute]

# `from_cv_results` gives a list of curves
assert_type(folds.fpr, list[_Curve])
assert_type(folds.tpr, list[_Curve])
assert_type(folds.roc_auc, list[float])
assert_type(folds.name, str | list[str] | None)
assert_type(folds.pos_label, Label | None)
assert_type(folds.line_, list[Line2D])
assert_type(folds.line_[0], Line2D)
assert_type(folds.chance_level_, Line2D | None)
assert_type(folds.ax_, Axes)
assert_type(folds.figure_, Figure)
as_display: RocCurveDisplay = folds

folds.line_.set_color("red")  # type: ignore[attr-defined]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # pyrefly: ignore[missing-attribute]
round(folds.roc_auc, 2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# plot

assert_type(display.plot(), RocCurveDisplay)
assert_type(display.plot(ax), RocCurveDisplay)
assert_type(display.plot(None, name=None, curve_kwargs=None, chance_level_kw=None), RocCurveDisplay)
assert_type(
    display.plot(ax=ax, name="my model", curve_kwargs=style, plot_chance_level=True, chance_level_kw=style, despine=True),
    RocCurveDisplay,
)
assert_type(
    display.plot(curve_kwargs={"color": "red", "lw": 2}, plot_chance_level=np_flag, chance_level_kw={"lw": 1}, despine=np_flag),
    RocCurveDisplay,
)
# a name and the arguments for matplotlib for each of the curves
assert_type(folds.plot(), _MultiFoldRocCurveDisplay)
assert_type(folds.plot(name=["a", "b"], curve_kwargs=[{"color": "red"}, {"lw": 2}]), _MultiFoldRocCurveDisplay)
assert_type(folds.plot(ax, name=["a", "b"], curve_kwargs=styles), _MultiFoldRocCurveDisplay)
assert_type(folds.plot(name="my model", curve_kwargs=style).line_, list[Line2D])

display.plot(ax, "my model")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
display.plot(figure)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(name=3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(name=("a", "b"))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(curve_kwargs="red")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
folds.plot(name=["a", "b"], curve_kwargs=({"color": "red"}, {"color": "blue"}))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
folds.plot(name=["a", "b"], curve_kwargs=["red", "blue"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(plot_chance_level=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(chance_level_kw=[{"color": "red"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(despine="no")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the arguments for matplotlib cannot be passed on their own
display.plot(color="red")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# from_estimator

assert_type(RocCurveDisplay.from_estimator(clf, X, y), RocCurveDisplay)
assert_type(RocCurveDisplay.from_estimator(clf, X, y, response_method="decision_function"), RocCurveDisplay)
assert_type(RocCurveDisplay.from_estimator(clf, X, y, response_method="auto", pos_label=1), RocCurveDisplay)
assert_type(
    RocCurveDisplay.from_estimator(
        clf,
        X,
        y,
        drop_intermediate=False,
        curve_kwargs={"color": "red", "lw": 2},
        plot_chance_level=True,
        chance_level_kw={"color": "red", "lw": 1},
        despine=True,
    ),
    RocCurveDisplay,
)
assert_type(
    RocCurveDisplay.from_estimator(
        clf, X, y, sample_weight=None, pos_label=None, name=None, ax=None, curve_kwargs=None, chance_level_kw=None
    ),
    RocCurveDisplay,
)
# what `X` can be is up to the estimator
assert_type(
    RocCurveDisplay.from_estimator(
        estimator=text_clf,
        X=texts,
        y=spam_or_ham,
        sample_weight=weights,
        drop_intermediate=np_flag,
        response_method="predict_proba",
        pos_label="spam",
        name="my model",
        ax=ax,
        curve_kwargs=style,
        plot_chance_level=np_flag,
        chance_level_kw=style,
        despine=np_flag,
    ),
    RocCurveDisplay,
)

RocCurveDisplay.from_estimator(clf, X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
RocCurveDisplay.from_estimator(clf, X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
RocCurveDisplay.from_estimator("clf", X, y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_estimator(clf, X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_estimator(clf, X, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_estimator(clf, X, y, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_estimator(clf, X, y, drop_intermediate=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_estimator(clf, X, y, response_method="predict")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_estimator(clf, X, y, pos_label=[1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_estimator(clf, X, y, name=["a", "b"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_estimator(clf, X, y, ax=figure)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_estimator(clf, X, y, curve_kwargs=[{"color": "red"}, {"color": "blue"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_estimator(clf, X, y, plot_chance_level=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_estimator(clf, X, y, chance_level_kw=[{"color": "red"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_estimator(clf, X, y, despine="no")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_estimator(clf, X, y, color="red")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# from_predictions

assert_type(RocCurveDisplay.from_predictions(y, y_score), RocCurveDisplay)
assert_type(RocCurveDisplay.from_predictions([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), RocCurveDisplay)
assert_type(
    RocCurveDisplay.from_predictions(
        y,
        y_score,
        drop_intermediate=False,
        pos_label=1,
        curve_kwargs={"color": "red", "lw": 2},
        plot_chance_level=True,
        chance_level_kw={"color": "red", "lw": 1},
        despine=True,
    ),
    RocCurveDisplay,
)
assert_type(
    RocCurveDisplay.from_predictions(
        y, y_score, sample_weight=None, pos_label=None, name=None, ax=None, curve_kwargs=None, chance_level_kw=None
    ),
    RocCurveDisplay,
)
assert_type(
    RocCurveDisplay.from_predictions(
        y_true=spam_or_ham,
        y_score=y_score,
        sample_weight=weights,
        drop_intermediate=np_flag,
        pos_label="spam",
        name="my model",
        ax=ax,
        curve_kwargs=style,
        plot_chance_level=np_flag,
        chance_level_kw=style,
        despine=np_flag,
    ),
    RocCurveDisplay,
)

RocCurveDisplay.from_predictions(y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
RocCurveDisplay.from_predictions(y, y_score, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
RocCurveDisplay.from_predictions(None, y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions([[0, 1], [1, 0]], y_score)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions(y, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions([0, 1], ["low", "high"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions([0, 1], [[0.9, 0.1], [0.2, 0.8]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions(y, y_score, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions(y, y_score, drop_intermediate=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions(y, y_score, pos_label=[1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions(y, y_score, name=["a", "b"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions(y, y_score, ax=figure)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions(y, y_score, curve_kwargs=[{"color": "red"}, {"color": "blue"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions(y, y_score, plot_chance_level=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions(y, y_score, chance_level_kw=[{"color": "red"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions(y, y_score, despine="no")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_predictions(y, y_score, color="red")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# the old name of `y_score`
RocCurveDisplay.from_predictions(y, y_pred=y_score)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument, unexpected-keyword]

###
# from_cv_results

assert_type(RocCurveDisplay.from_cv_results(cv_results, X, y), _MultiFoldRocCurveDisplay)
assert_type(RocCurveDisplay.from_cv_results(cv_results, X, y, response_method="auto", pos_label=1), _MultiFoldRocCurveDisplay)
assert_type(RocCurveDisplay.from_cv_results(cv_results, X, y, response_method="decision_function"), _MultiFoldRocCurveDisplay)
assert_type(
    RocCurveDisplay.from_cv_results(
        cv_results,
        X,
        y,
        drop_intermediate=False,
        curve_kwargs={"color": "red", "lw": 2},
        plot_chance_level=True,
        chance_level_kwargs={"color": "red", "lw": 1},
        despine=True,
    ),
    _MultiFoldRocCurveDisplay,
)
assert_type(
    RocCurveDisplay.from_cv_results(
        cv_results, X, y, sample_weight=None, pos_label=None, ax=None, name=None, curve_kwargs=None, chance_level_kwargs=None
    ),
    _MultiFoldRocCurveDisplay,
)
assert_type(
    RocCurveDisplay.from_cv_results(cv_results, X, y, name=["a", "b"], curve_kwargs=[{"color": "red"}, {"lw": 2}]),
    _MultiFoldRocCurveDisplay,
)
assert_type(RocCurveDisplay.from_cv_results(cv_results, X, y, name=["a", "b"], curve_kwargs=styles), _MultiFoldRocCurveDisplay)
assert_type(
    RocCurveDisplay.from_cv_results(
        cv_results=text_cv_results,
        X=texts,
        y=spam_or_ham,
        sample_weight=weights,
        drop_intermediate=np_flag,
        response_method="predict_proba",
        pos_label="spam",
        ax=ax,
        name="my model",
        curve_kwargs=style,
        plot_chance_level=np_flag,
        chance_level_kwargs=style,
        despine=np_flag,
    ),
    _MultiFoldRocCurveDisplay,
)

RocCurveDisplay.from_cv_results(cv_results, X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
RocCurveDisplay.from_cv_results(cv_results, X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
RocCurveDisplay.from_cv_results([cv_results], X, y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_cv_results(cv_results, X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_cv_results(cv_results, X, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_cv_results(cv_results, X, y, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_cv_results(cv_results, X, y, drop_intermediate=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_cv_results(cv_results, X, y, response_method="predict")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_cv_results(cv_results, X, y, pos_label=[1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_cv_results(cv_results, X, y, ax=figure)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_cv_results(cv_results, X, y, name=("a", "b"))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_cv_results(cv_results, X, y, curve_kwargs=({"color": "red"}, {"color": "blue"}))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_cv_results(cv_results, X, y, plot_chance_level=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_cv_results(cv_results, X, y, chance_level_kwargs=[{"color": "red"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_cv_results(cv_results, X, y, despine="no")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
RocCurveDisplay.from_cv_results(cv_results, X, y, color="red")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# the other methods call this `chance_level_kw`
RocCurveDisplay.from_cv_results(cv_results, X, y, chance_level_kw=style)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# what `plot` gets from the display, as lists

assert_type(
    display._validate_plot_params(ax=ax, name="my model"), tuple[list[_Curve], list[_Curve], list[float] | None, list[str] | None]
)
assert_type(display._validate_plot_params(ax=None, name=None)[2], list[float] | None)
assert_type(folds._validate_plot_params(ax=None, name=["a", "b"])[3], list[str] | None)

display._validate_plot_params(ax=ax)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
display._validate_plot_params(name="my model")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
display._validate_plot_params(ax, None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
display._validate_plot_params(ax=figure, name=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display._validate_plot_params(ax=None, name=3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
