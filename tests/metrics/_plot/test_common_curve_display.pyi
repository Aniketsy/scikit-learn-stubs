from typing import Any, Self, assert_type

import numpy as np
import optype.numpy as onp

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    DetCurveDisplay,
    PrecisionRecallDisplay,
    PredictionErrorDisplay,
    RocCurveDisplay,
)
from sklearn.metrics._plot.precision_recall_curve import _MultiFoldPrecisionRecallDisplay
from sklearn.metrics._plot.roc_curve import _MultiFoldRocCurveDisplay
from sklearn.utils._plotting import _BinaryClassifierCurveDisplayMixin

# a classifier
class _Classifier(ClassifierMixin, BaseEstimator):
    classes_: onp.Array1D[np.int64]
    def fit(self, /, X: onp.ToFloat2D, y: onp.ToFloat1D) -> Self: ...
    def predict(self, /, X: onp.ToFloat2D) -> onp.Array1D[np.int64]: ...
    def predict_proba(self, /, X: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

# displays that inherit from those of scikit-learn
class _MyConfusionMatrixDisplay(ConfusionMatrixDisplay): ...
class _MyDetCurveDisplay(DetCurveDisplay): ...
class _MyPrecisionRecallDisplay(PrecisionRecallDisplay): ...
class _MyPredictionErrorDisplay(PredictionErrorDisplay): ...
class _MyRocCurveDisplay(RocCurveDisplay): ...

X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
y_pred: onp.Array1D[np.int64]
y_score: onp.Array1D[np.float64]
clf: _Classifier
cv_results: dict[str, Any]

confusion_matrix_display: ConfusionMatrixDisplay
det_curve_display: DetCurveDisplay
precision_recall_display: PrecisionRecallDisplay
prediction_error_display: PredictionErrorDisplay
roc_curve_display: RocCurveDisplay

###
# the displays that plot the curves of a binary classifier have a common base class

det_mixin: _BinaryClassifierCurveDisplayMixin = det_curve_display
precision_recall_mixin: _BinaryClassifierCurveDisplayMixin = precision_recall_display
roc_mixin: _BinaryClassifierCurveDisplayMixin = roc_curve_display

confusion_matrix_mixin: _BinaryClassifierCurveDisplayMixin = confusion_matrix_display  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
prediction_error_mixin: _BinaryClassifierCurveDisplayMixin = prediction_error_display  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]

###
# the class methods and `plot` return an instance of the class that they are used with

assert_type(_MyConfusionMatrixDisplay.from_estimator(clf, X, y), _MyConfusionMatrixDisplay)
assert_type(_MyConfusionMatrixDisplay.from_predictions(y, y_pred), _MyConfusionMatrixDisplay)
assert_type(_MyConfusionMatrixDisplay.from_predictions(y, y_pred).plot(), _MyConfusionMatrixDisplay)

assert_type(_MyDetCurveDisplay.from_estimator(clf, X, y), _MyDetCurveDisplay)
assert_type(_MyDetCurveDisplay.from_predictions(y, y_score), _MyDetCurveDisplay)
assert_type(_MyDetCurveDisplay.from_predictions(y, y_score).plot(), _MyDetCurveDisplay)

assert_type(_MyPrecisionRecallDisplay.from_estimator(clf, X, y), _MyPrecisionRecallDisplay)
assert_type(_MyPrecisionRecallDisplay.from_predictions(y, y_score), _MyPrecisionRecallDisplay)
assert_type(_MyPrecisionRecallDisplay.from_predictions(y, y_score).plot(), _MyPrecisionRecallDisplay)

assert_type(_MyPredictionErrorDisplay.from_estimator(clf, X, y), _MyPredictionErrorDisplay)
assert_type(_MyPredictionErrorDisplay.from_predictions(y, y_pred), _MyPredictionErrorDisplay)
assert_type(_MyPredictionErrorDisplay.from_predictions(y, y_pred).plot(), _MyPredictionErrorDisplay)

assert_type(_MyRocCurveDisplay.from_estimator(clf, X, y), _MyRocCurveDisplay)
assert_type(_MyRocCurveDisplay.from_predictions(y, y_score), _MyRocCurveDisplay)
assert_type(_MyRocCurveDisplay.from_predictions(y, y_score).plot(), _MyRocCurveDisplay)

# also with the arguments for matplotlib on their own, which is deprecated
assert_type(
    _MyDetCurveDisplay.from_estimator(clf, X, y, color="red"),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    _MyDetCurveDisplay,
)
assert_type(
    _MyDetCurveDisplay.from_predictions(y, y_score, color="red"),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    _MyDetCurveDisplay,
)
assert_type(
    _MyDetCurveDisplay.from_predictions(y, y_score).plot(color="red"),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    _MyDetCurveDisplay,
)
assert_type(
    _MyPrecisionRecallDisplay.from_estimator(clf, X, y, color="red"),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    _MyPrecisionRecallDisplay,
)
assert_type(
    _MyPrecisionRecallDisplay.from_predictions(y, y_score, color="red"),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    _MyPrecisionRecallDisplay,
)
assert_type(
    _MyPrecisionRecallDisplay.from_predictions(y, y_score).plot(color="red"),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    _MyPrecisionRecallDisplay,
)

# NOTE: `from_cv_results` gives a display with a list of curves, and not one of the subclass, which it is at runtime as well.
assert_type(_MyPrecisionRecallDisplay.from_cv_results(cv_results, X, y), _MultiFoldPrecisionRecallDisplay)
assert_type(_MyRocCurveDisplay.from_cv_results(cv_results, X, y), _MultiFoldRocCurveDisplay)
