from collections.abc import Mapping
from typing import Any, Self, assert_type

import numpy as np
import optype.numpy as onp
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sklearn._typing import Label
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import DetCurveDisplay, det_curve
from sklearn.utils import Tags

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

# the error rates of a curve
fpr: onp.Array1D[np.float64]
fnr: onp.Array1D[np.float64]
fpr_32: onp.Array1D[np.float32]
steps: onp.Array1D[np.int64]

ax: Axes
figure: Figure
# arguments for matplotlib that are kept in a variable
style: Mapping[str, str]
np_flag: np.bool

display: DetCurveDisplay

###
# the constructor

# as in the example of the documentation
example_fpr, example_fnr, thresholds = det_curve(y, y_score)
assert_type(DetCurveDisplay(fpr=example_fpr, fnr=example_fnr, name="example estimator"), DetCurveDisplay)

assert_type(DetCurveDisplay(fpr=fpr, fnr=fnr), DetCurveDisplay)
assert_type(DetCurveDisplay(fpr=fpr, fnr=fnr, name=None, pos_label=None), DetCurveDisplay)
assert_type(DetCurveDisplay(fpr=fpr, fnr=fnr, name="my model", pos_label="spam"), DetCurveDisplay)
assert_type(DetCurveDisplay(fpr=fpr_32, fnr=fpr_32, pos_label=1), DetCurveDisplay)
# the default of the old name of `name`
assert_type(DetCurveDisplay(fpr=fpr, fnr=fnr, name="my model", estimator_name="deprecated"), DetCurveDisplay)

# NOTE: The old name of `name` still works. It is deprecated, which mypy does not report with the settings of this project.
assert_type(
    DetCurveDisplay(fpr=fpr, fnr=fnr, pos_label=1, estimator_name="my model"),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    DetCurveDisplay,
)
assert_type(
    DetCurveDisplay(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        fpr=fpr_32, fnr=fpr_32, name=None, pos_label=None, estimator_name=None
    ),
    DetCurveDisplay,
)
assert_type(
    DetCurveDisplay(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        fpr=fpr, fnr=fnr, pos_label="spam", estimator_name="my model"
    ),
    DetCurveDisplay,
)

DetCurveDisplay(fpr=fpr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay(fnr=fnr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay(fpr, fnr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# the error rates have to be an array of floats
DetCurveDisplay(fpr=[0.0, 0.5, 1.0], fnr=fnr)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
DetCurveDisplay(fpr=fpr, fnr=[1.0, 0.5, 0.0])  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
DetCurveDisplay(fpr=steps, fnr=fnr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
DetCurveDisplay(fpr=fpr, fnr=steps)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# unlike the other displays of a curve, this one cannot hold several of them
DetCurveDisplay(fpr=[fpr, fpr], fnr=[fnr, fnr])  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
DetCurveDisplay(fpr=[fpr, fpr], fnr=fnr)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
DetCurveDisplay(fpr=fpr, fnr=[fnr, fnr])  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
DetCurveDisplay(fpr=fpr, fnr=fnr, name=["a", "b"])  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay(fpr=fpr, fnr=fnr, pos_label=[1])  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# either the one or the other
DetCurveDisplay(fpr=fpr, fnr=fnr, name="my model", estimator_name="my model")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay(fpr=fpr, fnr=fnr, estimator_name=3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the old name does not change what the other arguments can be
DetCurveDisplay(fpr=fpr, estimator_name="my model")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument, bad-argument-type]
DetCurveDisplay(fnr=fnr, estimator_name="my model")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument, bad-argument-type]
DetCurveDisplay(fpr=[0.0, 0.5, 1.0], fnr=fnr, estimator_name="my model")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay(fpr=fpr, fnr=[1.0, 0.5, 0.0], estimator_name="my model")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay(fpr=steps, fnr=fnr, estimator_name="my model")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay(fpr=fpr, fnr=steps, estimator_name="my model")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay(fpr=[fpr, fpr], fnr=fnr, estimator_name="my model")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay(fpr=fpr, fnr=[fnr, fnr], estimator_name="my model")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay(fpr=fpr, fnr=fnr, pos_label=[1], estimator_name="my model")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# the attributes

assert_type(display.fpr, onp.Array1D[np.float64] | Any)
assert_type(display.fnr, onp.Array1D[np.float64] | Any)
assert_type(display.name, str | Any)
assert_type(display.pos_label, Label | None)
assert_type(display.line_, Line2D)
assert_type(display.ax_, Axes)
assert_type(display.figure_, Figure)

name: str = display.name
no_name: int = display.name  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
# for the displays that are created by hand, it can be checked if there is a name
assert_type(display.name is None, bool)
# there is no chance level
display.chance_level_  # type: ignore[attr-defined]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # pyrefly: ignore[missing-attribute]

###
# plot

assert_type(display.plot(), DetCurveDisplay)
assert_type(display.plot(ax), DetCurveDisplay)
assert_type(display.plot(None, name=None, curve_kwargs=None), DetCurveDisplay)
assert_type(display.plot(ax=ax, name="my model", curve_kwargs=style), DetCurveDisplay)
assert_type(display.plot(curve_kwargs={"color": "red", "lw": 2}), DetCurveDisplay)

# NOTE: The arguments for matplotlib can still be passed on their own, which is deprecated as well.
assert_type(display.plot(color="red"), DetCurveDisplay)  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
assert_type(
    display.plot(None, name=None, curve_kwargs=None, color="red", lw=2),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    DetCurveDisplay,
)
assert_type(
    display.plot(ax=ax, name="my model", color="red"),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    DetCurveDisplay,
)

display.plot(ax, "my model")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
display.plot(figure)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
display.plot(name=["a", "b"])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
display.plot(curve_kwargs=[{"color": "red"}, {"color": "blue"}])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# either the one or the other
display.plot(curve_kwargs={"color": "red"}, lw=2)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# from_estimator

assert_type(DetCurveDisplay.from_estimator(clf, X, y), DetCurveDisplay)
assert_type(DetCurveDisplay.from_estimator(clf, X, y, response_method="decision_function"), DetCurveDisplay)
assert_type(DetCurveDisplay.from_estimator(clf, X, y, response_method="auto", pos_label=1), DetCurveDisplay)
assert_type(
    DetCurveDisplay.from_estimator(clf, X, y, drop_intermediate=False, curve_kwargs={"color": "red", "lw": 2}), DetCurveDisplay
)
assert_type(
    DetCurveDisplay.from_estimator(clf, X, y, sample_weight=None, pos_label=None, name=None, ax=None, curve_kwargs=None),
    DetCurveDisplay,
)
# what `X` can be is up to the estimator
assert_type(
    DetCurveDisplay.from_estimator(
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
    ),
    DetCurveDisplay,
)

# the same with the arguments for matplotlib on their own
assert_type(
    DetCurveDisplay.from_estimator(clf, X, y, color="red"),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    DetCurveDisplay,
)
assert_type(
    DetCurveDisplay.from_estimator(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        clf, X, y, drop_intermediate=False, response_method="decision_function", pos_label=1, color="red"
    ),
    DetCurveDisplay,
)
assert_type(
    DetCurveDisplay.from_estimator(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        clf,
        X,
        y,
        sample_weight=None,
        response_method="auto",
        pos_label=None,
        name=None,
        ax=None,
        curve_kwargs=None,
        color="red",
        lw=2,
    ),
    DetCurveDisplay,
)
assert_type(
    DetCurveDisplay.from_estimator(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        estimator=text_clf,
        X=texts,
        y=spam_or_ham,
        sample_weight=weights,
        drop_intermediate=np_flag,
        response_method="predict_proba",
        pos_label="spam",
        name="my model",
        ax=ax,
        color="red",
    ),
    DetCurveDisplay,
)

DetCurveDisplay.from_estimator(clf, X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_estimator(clf, X, y, weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_estimator("clf", X, y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_estimator(clf, X, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_estimator(clf, X, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_estimator(clf, X, y, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_estimator(clf, X, y, drop_intermediate=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_estimator(clf, X, y, response_method="predict")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_estimator(clf, X, y, pos_label=[1])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_estimator(clf, X, y, name=["a", "b"])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_estimator(clf, X, y, ax=figure)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_estimator(clf, X, y, curve_kwargs=[{"color": "red"}, {"color": "blue"}])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_estimator(clf, X, y, curve_kwargs={"color": "red"}, lw=2)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# from_predictions

assert_type(DetCurveDisplay.from_predictions(y, y_score), DetCurveDisplay)
assert_type(DetCurveDisplay.from_predictions([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), DetCurveDisplay)
assert_type(
    DetCurveDisplay.from_predictions(y, y_score, drop_intermediate=False, pos_label=1, curve_kwargs={"color": "red", "lw": 2}),
    DetCurveDisplay,
)
assert_type(
    DetCurveDisplay.from_predictions(y, y_score, sample_weight=None, pos_label=None, name=None, ax=None, curve_kwargs=None),
    DetCurveDisplay,
)
assert_type(
    DetCurveDisplay.from_predictions(
        y_true=spam_or_ham,
        y_score=y_score,
        sample_weight=weights,
        drop_intermediate=np_flag,
        pos_label="spam",
        name="my model",
        ax=ax,
        curve_kwargs=style,
    ),
    DetCurveDisplay,
)

# the same with the arguments for matplotlib on their own
assert_type(
    DetCurveDisplay.from_predictions(y, y_score, color="red"),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    DetCurveDisplay,
)
assert_type(
    DetCurveDisplay.from_predictions(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], drop_intermediate=False, pos_label=1, color="red"
    ),
    DetCurveDisplay,
)
assert_type(
    DetCurveDisplay.from_predictions(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        y, y_score, sample_weight=None, pos_label=None, name=None, ax=None, curve_kwargs=None, color="red", lw=2
    ),
    DetCurveDisplay,
)
assert_type(
    DetCurveDisplay.from_predictions(  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
        y_true=spam_or_ham,
        y_score=y_score,
        sample_weight=weights,
        drop_intermediate=np_flag,
        pos_label="spam",
        name="my model",
        ax=ax,
        color="red",
    ),
    DetCurveDisplay,
)

DetCurveDisplay.from_predictions(y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_predictions(y, y_score, weights)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_predictions(None, y_score)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_predictions([[0, 1], [1, 0]], y_score)  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_predictions(y, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_predictions([0, 1], ["low", "high"])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_predictions([0, 1], [[0.9, 0.1], [0.2, 0.8]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_predictions(y, y_score, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_predictions(y, y_score, drop_intermediate=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_predictions(y, y_score, pos_label=[1])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_predictions(y, y_score, name=["a", "b"])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_predictions(y, y_score, ax=figure)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_predictions(y, y_score, curve_kwargs=[{"color": "red"}, {"color": "blue"}])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DetCurveDisplay.from_predictions(y, y_score, curve_kwargs={"color": "red"}, lw=2)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# there are no methods for several curves
DetCurveDisplay.from_cv_results  # type: ignore[attr-defined]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # pyrefly: ignore[missing-attribute]
