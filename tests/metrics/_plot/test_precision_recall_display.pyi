from collections.abc import Mapping
from typing import Any, Self, assert_type

import numpy as np
import optype.numpy as onp
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sklearn._typing import Label
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import PrecisionRecallDisplay, average_precision_score, precision_recall_curve
from sklearn.metrics._plot.precision_recall_curve import _MultiFoldPrecisionRecallDisplay
from sklearn.utils import Tags

# the precisions or the recalls of a curve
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

# an array-like that is not a list, such as a series of pandas
class _Series:
    def __len__(self, /) -> int: ...
    def __array__(self, /) -> onp.Array1D[np.int64]: ...

X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
y_series: _Series
y_score: onp.Array1D[np.float64]
weights: onp.Array1D[np.float64]
clf: _Classifier
# the same for data that is not numeric
texts: list[str]
spam_or_ham: list[str]
spam_or_ham_array: onp.Array1D[np.str_]
text_clf: _TextClassifier
# what `cross_validate` returns
cv_results: dict[str, Any]
# any other mapping works as well
text_cv_results: Mapping[str, object]

precision: _Curve
recall: _Curve
precision_32: onp.Array1D[np.float32]
steps: onp.Array1D[np.int64]

ax: Axes
figure: Figure
# arguments for matplotlib that are kept in a variable
style: Mapping[str, str]
styles: list[dict[str, str]]
np_flag: np.bool

# a display of one curve, and one with a curve for each fold
display: PrecisionRecallDisplay
folds: _MultiFoldPrecisionRecallDisplay

###
# the constructor

# as in the example of the documentation
example_precision, example_recall, thresholds = precision_recall_curve(y, y_score)
assert_type(PrecisionRecallDisplay(precision=example_precision, recall=example_recall), PrecisionRecallDisplay)
example_average = average_precision_score(y, y_score)
assert_type(PrecisionRecallDisplay(example_precision, example_recall, average_precision=example_average), PrecisionRecallDisplay)

# one curve
assert_type(PrecisionRecallDisplay(precision, recall), PrecisionRecallDisplay)
assert_type(
    PrecisionRecallDisplay(precision, recall, average_precision=None, name=None, pos_label=None, prevalence_pos_label=None),
    PrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay(
        precision=precision, recall=recall, average_precision=0.9, name="my model", pos_label="spam", prevalence_pos_label=0.5
    ),
    PrecisionRecallDisplay,
)
assert_type(PrecisionRecallDisplay(precision_32, steps, pos_label=1), PrecisionRecallDisplay)
assert_type(PrecisionRecallDisplay(steps, precision_32), PrecisionRecallDisplay)
# several curves
assert_type(PrecisionRecallDisplay([precision, precision], [recall, recall]), PrecisionRecallDisplay)
assert_type(
    PrecisionRecallDisplay(
        [precision, precision], [recall, recall], average_precision=None, name=None, pos_label=None, prevalence_pos_label=None
    ),
    PrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay(
        precision=[precision, precision],
        recall=[recall, recall],
        average_precision=[0.9, 0.8],
        name=["a", "b"],
        pos_label=1,
        prevalence_pos_label=[0.5, 0.4],
    ),
    PrecisionRecallDisplay,
)
# with one name for all of them
assert_type(
    PrecisionRecallDisplay([precision, precision], [recall, recall], name="my model", pos_label="spam"), PrecisionRecallDisplay
)

PrecisionRecallDisplay(precision)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay(recall=recall)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay([precision, precision])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay(recall=[recall, recall])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay(precision, recall, 0.9)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay([precision, precision], [recall, recall], [0.9, 0.8])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay(None, recall)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# an array holds the values of one curve, so it has one dimension
PrecisionRecallDisplay(X, X)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# a list is taken for several curves, so the precisions and the recalls of one curve have to be an array
PrecisionRecallDisplay([1.0, 0.5, 0.0], recall)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay(precision, [1.0, 0.5, 0.0])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay([1.0, 0.5, 0.0], [1.0, 0.5, 0.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay([1.0, 0.5, 0.0], [recall, recall, recall])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay([precision, precision, precision], [1.0, 0.5, 0.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay([precision, precision], recall)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay(precision, [recall, recall])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay((precision, precision), [recall, recall])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay([precision, precision], (recall, recall))  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the other values are given for each of the curves
PrecisionRecallDisplay(precision, recall, average_precision=[0.9, 0.8])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay(precision, recall, name=["a", "b"])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay(precision, recall, prevalence_pos_label=[0.5, 0.4])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay([precision, precision], [recall, recall], average_precision=0.9)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay([precision, precision], [recall, recall], name=("a", "b"))  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay([precision, precision], [recall, recall], prevalence_pos_label=0.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay(precision, recall, pos_label=[1])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay([precision, precision], [recall, recall], pos_label=[1, 1])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the old name of `name`
PrecisionRecallDisplay(precision, recall, estimator_name="my model")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###
# the attributes

assert_type(display.precision, _Curve | Any)
assert_type(display.recall, _Curve | Any)
assert_type(display.average_precision, float | Any)
assert_type(display.name, str | Any)
assert_type(display.pos_label, Label | None)
assert_type(display.prevalence_pos_label, float | Any)
assert_type(display.line_, Line2D | Any)
assert_type(display.chance_level_, Line2D | Any | None)
assert_type(display.ax_, Axes)
assert_type(display.figure_, Figure)

# they can be used as what they are for one curve,
line: Line2D = display.line_
average: float = display.average_precision
prevalence: float = display.prevalence_pos_label
# and a mistake is found
display.line_.set_colour("red")  # type: ignore[union-attr]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # pyrefly: ignore[missing-attribute]
display.line_[0]  # type: ignore[index]  # pyright: ignore[reportIndexIssue]  # pyrefly: ignore[bad-index]
no_average: str = display.average_precision  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
# for the displays that are created by hand, it can be checked if there is a value
assert_type(display.average_precision is None, bool)
assert_type(display.name is None, bool)
assert_type(display.prevalence_pos_label is None, bool)
# the chance level is only there if it was asked for
display.chance_level_.set_color("red")  # type: ignore[union-attr]  # pyright: ignore[reportOptionalMemberAccess]  # pyrefly: ignore[missing-attribute]

# `from_cv_results` gives a list of curves
assert_type(folds.precision, list[_Curve])
assert_type(folds.recall, list[_Curve])
assert_type(folds.average_precision, list[float])
assert_type(folds.name, str | list[str] | None)
assert_type(folds.pos_label, Label | None)
assert_type(folds.prevalence_pos_label, list[float])
assert_type(folds.line_, list[Line2D])
assert_type(folds.line_[0], Line2D)
assert_type(folds.chance_level_, list[Line2D] | None)
assert_type(folds.ax_, Axes)
assert_type(folds.figure_, Figure)
as_display: PrecisionRecallDisplay = folds

folds.line_.set_color("red")  # type: ignore[attr-defined]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # pyrefly: ignore[missing-attribute]
round(folds.average_precision, 2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# plot

assert_type(display.plot(), PrecisionRecallDisplay)
assert_type(display.plot(ax), PrecisionRecallDisplay)
assert_type(display.plot(None, name=None, curve_kwargs=None, chance_level_kw=None), PrecisionRecallDisplay)
assert_type(
    display.plot(ax=ax, name="my model", curve_kwargs=style, plot_chance_level=True, chance_level_kw=style, despine=True),
    PrecisionRecallDisplay,
)
assert_type(
    display.plot(curve_kwargs={"color": "red", "lw": 2}, plot_chance_level=np_flag, chance_level_kw={"lw": 1}, despine=np_flag),
    PrecisionRecallDisplay,
)
# a name and the arguments for matplotlib for each of the curves
assert_type(folds.plot(), _MultiFoldPrecisionRecallDisplay)
assert_type(folds.plot(name=["a", "b"], curve_kwargs=[{"color": "red"}, {"lw": 2}]), _MultiFoldPrecisionRecallDisplay)
assert_type(folds.plot(ax, name=["a", "b"], curve_kwargs=styles), _MultiFoldPrecisionRecallDisplay)
assert_type(folds.plot(name="my model", curve_kwargs=style).line_, list[Line2D])

# NOTE: The arguments for matplotlib can still be passed on their own. That is deprecated, which mypy does not report with the
# settings of this project.
assert_type(display.plot(color="red"), PrecisionRecallDisplay)  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
assert_type(
    display.plot(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        None, name=None, curve_kwargs=None, chance_level_kw=None, color="red", lw=2
    ),
    PrecisionRecallDisplay,
)
assert_type(
    display.plot(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        plot_chance_level=True, chance_level_kw={"color": "red", "lw": 1}, despine=True, color="red"
    ),
    PrecisionRecallDisplay,
)
assert_type(
    display.plot(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        ax=ax, name="my model", plot_chance_level=np_flag, chance_level_kw=style, despine=np_flag, color="red"
    ),
    PrecisionRecallDisplay,
)
assert_type(
    folds.plot(name=["my model"], color="red"),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    _MultiFoldPrecisionRecallDisplay,
)

display.plot(ax, "my model")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
display.plot(figure)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
display.plot(name=3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
display.plot(name=("a", "b"))  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
display.plot(curve_kwargs="red")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
folds.plot(name=["a", "b"], curve_kwargs=({"color": "red"}, {"color": "blue"}))  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
folds.plot(name=["a", "b"], curve_kwargs=["red", "blue"])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
display.plot(plot_chance_level=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
display.plot(plot_chance_level=True, chance_level_kw=[{"color": "red"}])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
display.plot(despine="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# either the one or the other
display.plot(curve_kwargs={"color": "red"}, lw=2)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# from_estimator

assert_type(PrecisionRecallDisplay.from_estimator(clf, X, y), PrecisionRecallDisplay)
assert_type(PrecisionRecallDisplay.from_estimator(clf, X, y, response_method="decision_function"), PrecisionRecallDisplay)
assert_type(PrecisionRecallDisplay.from_estimator(clf, X, y, response_method="auto", pos_label=1), PrecisionRecallDisplay)
assert_type(
    PrecisionRecallDisplay.from_estimator(
        clf,
        X,
        y,
        drop_intermediate=True,
        curve_kwargs={"color": "red", "lw": 2},
        plot_chance_level=True,
        chance_level_kw={"color": "red", "lw": 1},
        despine=True,
    ),
    PrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_estimator(
        clf, X, y, sample_weight=None, pos_label=None, name=None, ax=None, curve_kwargs=None, chance_level_kw=None
    ),
    PrecisionRecallDisplay,
)
# what `X` can be is up to the estimator
assert_type(
    PrecisionRecallDisplay.from_estimator(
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
    PrecisionRecallDisplay,
)

# the same with the arguments for matplotlib on their own
assert_type(
    PrecisionRecallDisplay.from_estimator(clf, X, y, color="red"),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    PrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_estimator(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        clf,
        X,
        y,
        drop_intermediate=True,
        response_method="decision_function",
        pos_label=1,
        plot_chance_level=True,
        chance_level_kw={"color": "red", "lw": 1},
        despine=True,
        color="red",
    ),
    PrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_estimator(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        clf,
        X,
        y,
        sample_weight=None,
        response_method="auto",
        pos_label=None,
        name=None,
        ax=None,
        curve_kwargs=None,
        chance_level_kw=None,
        color="red",
        lw=2,
    ),
    PrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_estimator(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        estimator=text_clf,
        X=texts,
        y=spam_or_ham,
        sample_weight=weights,
        drop_intermediate=np_flag,
        response_method="predict_proba",
        pos_label="spam",
        name="my model",
        ax=ax,
        plot_chance_level=np_flag,
        chance_level_kw=style,
        despine=np_flag,
        color="red",
    ),
    PrecisionRecallDisplay,
)

PrecisionRecallDisplay.from_estimator(clf, X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, y, weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator("clf", X, y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, y, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, y, drop_intermediate=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, y, response_method="predict")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, y, pos_label=[1])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, y, name=["a", "b"])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, y, ax=figure)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, y, curve_kwargs=[{"color": "red"}, {"color": "blue"}])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, y, plot_chance_level=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, y, plot_chance_level=True, chance_level_kw=[{"color": "red"}])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, y, despine="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_estimator(clf, X, y, curve_kwargs={"color": "red"}, lw=2)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# from_predictions

assert_type(PrecisionRecallDisplay.from_predictions(y, y_score), PrecisionRecallDisplay)
assert_type(PrecisionRecallDisplay.from_predictions([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), PrecisionRecallDisplay)
assert_type(
    PrecisionRecallDisplay.from_predictions(
        y,
        y_score,
        drop_intermediate=True,
        pos_label=1,
        curve_kwargs={"color": "red", "lw": 2},
        plot_chance_level=True,
        chance_level_kw={"color": "red", "lw": 1},
        despine=True,
    ),
    PrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_predictions(
        y, y_score, sample_weight=None, pos_label=None, name=None, ax=None, curve_kwargs=None, chance_level_kw=None
    ),
    PrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_predictions(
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
    PrecisionRecallDisplay,
)

# the same with the arguments for matplotlib on their own
assert_type(
    PrecisionRecallDisplay.from_predictions(y, y_score, color="red"),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    PrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_predictions(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        [0, 0, 1, 1],
        [0.1, 0.4, 0.35, 0.8],
        drop_intermediate=True,
        pos_label=1,
        plot_chance_level=True,
        chance_level_kw={"color": "red", "lw": 1},
        despine=True,
        color="red",
    ),
    PrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_predictions(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        y,
        y_score,
        sample_weight=None,
        pos_label=None,
        name=None,
        ax=None,
        curve_kwargs=None,
        chance_level_kw=None,
        color="red",
        lw=2,
    ),
    PrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_predictions(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        y_true=spam_or_ham,
        y_score=y_score,
        sample_weight=weights,
        drop_intermediate=np_flag,
        pos_label="spam",
        name="my model",
        ax=ax,
        plot_chance_level=np_flag,
        chance_level_kw=style,
        despine=np_flag,
        color="red",
    ),
    PrecisionRecallDisplay,
)

PrecisionRecallDisplay.from_predictions(y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions(y, y_score, weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions(None, y_score)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions([[0, 1], [1, 0]], y_score)  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions(y, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions([0, 1], ["low", "high"])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions([0, 1], [[0.9, 0.1], [0.2, 0.8]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions(y, y_score, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions(y, y_score, drop_intermediate=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions(y, y_score, pos_label=[1])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions(y, y_score, name=["a", "b"])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions(y, y_score, ax=figure)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions(y, y_score, curve_kwargs=[{"color": "red"}, {"color": "blue"}])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions(y, y_score, plot_chance_level=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions(y, y_score, plot_chance_level=True, chance_level_kw=[{"color": "red"}])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions(y, y_score, despine="no")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PrecisionRecallDisplay.from_predictions(y, y_score, curve_kwargs={"color": "red"}, lw=2)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# from_cv_results

assert_type(PrecisionRecallDisplay.from_cv_results(cv_results, X, y), _MultiFoldPrecisionRecallDisplay)
assert_type(
    PrecisionRecallDisplay.from_cv_results(cv_results, X, y, response_method="auto", pos_label=1),
    _MultiFoldPrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_cv_results(cv_results, X, y, response_method="decision_function"),
    _MultiFoldPrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_cv_results(
        cv_results,
        X,
        y,
        drop_intermediate=True,
        curve_kwargs={"color": "red", "lw": 2},
        plot_chance_level=True,
        chance_level_kwargs={"color": "red", "lw": 1},
        despine=True,
    ),
    _MultiFoldPrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_cv_results(
        cv_results, X, y, sample_weight=None, pos_label=None, name=None, ax=None, curve_kwargs=None, chance_level_kwargs=None
    ),
    _MultiFoldPrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_cv_results(cv_results, X, y, name=["a", "b"], curve_kwargs=[{"color": "red"}, {"lw": 2}]),
    _MultiFoldPrecisionRecallDisplay,
)
assert_type(
    PrecisionRecallDisplay.from_cv_results(cv_results, X, y, name=["a", "b"], curve_kwargs=styles),
    _MultiFoldPrecisionRecallDisplay,
)
# NOTE: `y` is documented as an array-like, but a list raises an `AttributeError` in scikit-learn 1.10.0.
assert_type(PrecisionRecallDisplay.from_cv_results(cv_results, X, y_series), _MultiFoldPrecisionRecallDisplay)
assert_type(
    PrecisionRecallDisplay.from_cv_results(
        cv_results=text_cv_results,
        X=texts,
        y=spam_or_ham_array,
        sample_weight=weights,
        drop_intermediate=np_flag,
        response_method="predict_proba",
        pos_label="spam",
        name="my model",
        ax=ax,
        curve_kwargs=style,
        plot_chance_level=np_flag,
        chance_level_kwargs=style,
        despine=np_flag,
    ),
    _MultiFoldPrecisionRecallDisplay,
)

PrecisionRecallDisplay.from_cv_results(cv_results, X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
PrecisionRecallDisplay.from_cv_results(cv_results, X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
PrecisionRecallDisplay.from_cv_results([cv_results], X, y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PrecisionRecallDisplay.from_cv_results(cv_results, X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PrecisionRecallDisplay.from_cv_results(cv_results, X, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PrecisionRecallDisplay.from_cv_results(cv_results, X, y, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PrecisionRecallDisplay.from_cv_results(cv_results, X, y, drop_intermediate=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PrecisionRecallDisplay.from_cv_results(cv_results, X, y, response_method="predict")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PrecisionRecallDisplay.from_cv_results(cv_results, X, y, pos_label=[1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PrecisionRecallDisplay.from_cv_results(cv_results, X, y, name=("a", "b"))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PrecisionRecallDisplay.from_cv_results(cv_results, X, y, ax=figure)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PrecisionRecallDisplay.from_cv_results(cv_results, X, y, curve_kwargs=({"color": "red"}, {"color": "blue"}))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PrecisionRecallDisplay.from_cv_results(cv_results, X, y, plot_chance_level=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PrecisionRecallDisplay.from_cv_results(cv_results, X, y, plot_chance_level=True, chance_level_kwargs=[{"color": "red"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PrecisionRecallDisplay.from_cv_results(cv_results, X, y, despine="no")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the other methods call this `chance_level_kw`
PrecisionRecallDisplay.from_cv_results(cv_results, X, y, chance_level_kw=style)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# unlike in the other methods, the arguments for matplotlib cannot be passed on their own
PrecisionRecallDisplay.from_cv_results(cv_results, X, y, color="red")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# what `plot` gets from the display, as lists

assert_type(
    display._validate_plot_params(ax=ax, name="my model"),
    tuple[list[_Curve], list[_Curve], list[float] | None, list[str] | None, list[float] | None],
)
assert_type(display._validate_plot_params(ax=None, name=None)[2], list[float] | None)
assert_type(folds._validate_plot_params(ax=None, name=["a", "b"])[3], list[str] | None)

display._validate_plot_params(ax=ax)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
display._validate_plot_params(name="my model")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
display._validate_plot_params(ax, None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
display._validate_plot_params(ax=figure, name=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display._validate_plot_params(ax=None, name=3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
