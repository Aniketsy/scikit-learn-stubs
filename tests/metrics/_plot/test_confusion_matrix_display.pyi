from collections.abc import Mapping
from typing import Any, Self, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from matplotlib.image import AxesImage

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.utils import Tags

# a classifier
class _Classifier(ClassifierMixin, BaseEstimator):
    classes_: onp.Array1D[np.int64]
    def fit(self, /, X: onp.ToFloat2D, y: onp.ToFloat1D) -> Self: ...
    def predict(self, /, X: onp.ToFloat2D) -> onp.Array1D[np.int64]: ...

# a classifier of texts, which does not inherit from `BaseEstimator`
class _TextClassifier:
    classes_: onp.Array1D[np.str_]
    def __sklearn_tags__(self, /) -> Tags: ...
    def fit(self, /, X: list[str], y: list[str]) -> Self: ...
    def predict(self, /, X: list[str]) -> onp.Array1D[np.str_]: ...

X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
y_pred: onp.Array1D[np.int64]
weights: onp.Array1D[np.float64]
clf: _Classifier
# the same for data that is not numeric
texts: list[str]
spam_or_ham: list[str]
spam_or_ham_pred: onp.Array1D[np.str_]
text_clf: _TextClassifier

counts: onp.Array2D[np.int64]
fractions: onp.Array2D[np.float64]
table: list[list[int]]

ax: Axes
figure: Figure
colormap: Colormap
# arguments for matplotlib that are kept in a variable
style: Mapping[str, str]
np_flag: np.bool

display: ConfusionMatrixDisplay

###
# the constructor

# as in the example of the documentation
example = confusion_matrix(y, y_pred, labels=clf.classes_)
assert_type(ConfusionMatrixDisplay(confusion_matrix=example, display_labels=clf.classes_), ConfusionMatrixDisplay)

assert_type(ConfusionMatrixDisplay(counts), ConfusionMatrixDisplay)
assert_type(ConfusionMatrixDisplay(fractions, display_labels=None), ConfusionMatrixDisplay)
assert_type(ConfusionMatrixDisplay(counts, display_labels=["ham", "spam"]), ConfusionMatrixDisplay)

ConfusionMatrixDisplay()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
# a list of lists cannot be plotted
ConfusionMatrixDisplay(table)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay(y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay(counts, display_labels=3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay(counts, ["ham", "spam"])  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# the attributes

assert_type(display.confusion_matrix, onp.Array2D[npc.floating | npc.integer])
assert_type(display.display_labels, onp.Array1D[Any] | Any)
assert_type(display.im_, AxesImage)
assert_type(display.text_, onp.Array2D[Any] | Any)
assert_type(display.ax_, Axes)
assert_type(display.figure_, Figure)

# the texts can be changed without checking if there are any,
assert_type(display.text_[0, 0], Any)
# but it can also be checked
assert_type(display.text_ is None, bool)
no_texts: int = display.text_  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
no_labels: int = display.display_labels  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]

###
# plot

assert_type(display.plot(), ConfusionMatrixDisplay)
assert_type(display.plot(cmap=colormap, values_format=None, ax=None, im_kw=None, text_kw=None), ConfusionMatrixDisplay)
assert_type(
    display.plot(include_values=False, cmap="Blues", xticks_rotation="horizontal", colorbar=False), ConfusionMatrixDisplay
)
assert_type(display.plot(xticks_rotation=45), ConfusionMatrixDisplay)
assert_type(display.plot(xticks_rotation=22.5), ConfusionMatrixDisplay)
assert_type(display.plot(xticks_rotation=np.float32(22.5)), ConfusionMatrixDisplay)
assert_type(display.plot(im_kw={"vmin": 0, "gid": "a"}, text_kw={"color": "red", "size": 8}), ConfusionMatrixDisplay)
assert_type(
    display.plot(
        include_values=np_flag,
        cmap="viridis",
        xticks_rotation="vertical",
        values_format=".2f",
        ax=ax,
        colorbar=np_flag,
        im_kw=style,
        text_kw=style,
    ),
    ConfusionMatrixDisplay,
)

# `ax` cannot be passed by position, unlike for the other displays
display.plot(ax)  # type: ignore[call-arg, arg-type]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
display.plot(include_values=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(cmap=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(xticks_rotation="diagonal")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(xticks_rotation=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(values_format=2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(ax=figure)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(colorbar=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(im_kw=[{"vmin": 0}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(text_kw=[{"color": "red"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# from_estimator

assert_type(ConfusionMatrixDisplay.from_estimator(clf, X, y), ConfusionMatrixDisplay)
assert_type(
    ConfusionMatrixDisplay.from_estimator(clf, X, y, labels=clf.classes_, display_labels=clf.classes_), ConfusionMatrixDisplay
)
assert_type(
    ConfusionMatrixDisplay.from_estimator(
        clf, X, y, include_values=True, colorbar=False, im_kw={"vmin": 0, "gid": "a"}, text_kw={"color": "red", "size": 8}
    ),
    ConfusionMatrixDisplay,
)
assert_type(
    ConfusionMatrixDisplay.from_estimator(
        clf,
        X,
        y,
        labels=None,
        sample_weight=None,
        normalize=None,
        display_labels=None,
        values_format=None,
        cmap=colormap,
        ax=None,
        im_kw=None,
        text_kw=None,
    ),
    ConfusionMatrixDisplay,
)
assert_type(ConfusionMatrixDisplay.from_estimator(clf, X, y, normalize="pred", xticks_rotation=45), ConfusionMatrixDisplay)
assert_type(
    ConfusionMatrixDisplay.from_estimator(clf, X, y, normalize="all", xticks_rotation="horizontal"), ConfusionMatrixDisplay
)
# what `X` can be is up to the estimator
assert_type(
    ConfusionMatrixDisplay.from_estimator(
        estimator=text_clf,
        X=texts,
        y=spam_or_ham,
        labels=["spam", "ham"],
        sample_weight=weights,
        normalize="true",
        display_labels=["Spam", "Ham"],
        include_values=np_flag,
        xticks_rotation="vertical",
        values_format=".2f",
        cmap="viridis",
        ax=ax,
        colorbar=np_flag,
        im_kw=style,
        text_kw=style,
    ),
    ConfusionMatrixDisplay,
)

ConfusionMatrixDisplay.from_estimator(clf, X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
ConfusionMatrixDisplay.from_estimator(clf, X, y, [0, 1])  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
ConfusionMatrixDisplay.from_estimator("clf", X, y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, labels=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, normalize=True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, normalize="rows")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, display_labels=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, include_values=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, xticks_rotation="diagonal")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, xticks_rotation=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, values_format=2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, cmap=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, ax=figure)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, colorbar=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, im_kw=[{"vmin": 0}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_estimator(clf, X, y, text_kw=[{"color": "red"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# from_predictions

assert_type(ConfusionMatrixDisplay.from_predictions(y, y_pred), ConfusionMatrixDisplay)
assert_type(ConfusionMatrixDisplay.from_predictions([0, 1, 0, 1], [0, 1, 1, 1]), ConfusionMatrixDisplay)
assert_type(
    ConfusionMatrixDisplay.from_predictions(y, y_pred, labels=clf.classes_, display_labels=clf.classes_), ConfusionMatrixDisplay
)
assert_type(
    ConfusionMatrixDisplay.from_predictions(
        y, y_pred, include_values=True, colorbar=False, im_kw={"vmin": 0, "gid": "a"}, text_kw={"color": "red", "size": 8}
    ),
    ConfusionMatrixDisplay,
)
assert_type(
    ConfusionMatrixDisplay.from_predictions(
        y,
        y_pred,
        labels=None,
        sample_weight=None,
        normalize=None,
        display_labels=None,
        values_format=None,
        cmap=colormap,
        ax=None,
        im_kw=None,
        text_kw=None,
    ),
    ConfusionMatrixDisplay,
)
assert_type(ConfusionMatrixDisplay.from_predictions(y, y_pred, normalize="pred", xticks_rotation=45), ConfusionMatrixDisplay)
assert_type(
    ConfusionMatrixDisplay.from_predictions(y, y_pred, normalize="all", xticks_rotation="horizontal"), ConfusionMatrixDisplay
)
assert_type(
    ConfusionMatrixDisplay.from_predictions(
        y_true=spam_or_ham,
        y_pred=spam_or_ham_pred,
        labels=["spam", "ham"],
        sample_weight=weights,
        normalize="true",
        display_labels=["Spam", "Ham"],
        include_values=np_flag,
        xticks_rotation="vertical",
        values_format=".2f",
        cmap="viridis",
        ax=ax,
        colorbar=np_flag,
        im_kw=style,
        text_kw=style,
    ),
    ConfusionMatrixDisplay,
)

ConfusionMatrixDisplay.from_predictions(y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
ConfusionMatrixDisplay.from_predictions(y, y_pred, [0, 1])  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
ConfusionMatrixDisplay.from_predictions(None, y_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions([[0, 1], [1, 0]], y_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, labels=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, normalize=True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, normalize="rows")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, display_labels=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, include_values=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, xticks_rotation="diagonal")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, xticks_rotation=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, values_format=2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, cmap=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, ax=figure)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, colorbar=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, im_kw=[{"vmin": 0}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ConfusionMatrixDisplay.from_predictions(y, y_pred, text_kw=[{"color": "red"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
