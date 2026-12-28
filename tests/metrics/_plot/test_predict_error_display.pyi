from collections.abc import Mapping
from typing import Any, Self, assert_type

import numpy as np
import optype.numpy as onp
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import PredictionErrorDisplay

# a regressor
class _Regressor(RegressorMixin, BaseEstimator):
    def fit(self, /, X: onp.ToFloat2D, y: onp.ToFloat1D) -> Self: ...
    def predict(self, /, X: onp.ToFloat2D) -> onp.Array1D[np.float64]: ...

# a regressor of texts, which does not inherit from `BaseEstimator`
class _TextRegressor:
    def fit(self, /, X: list[str], y: onp.ToFloat1D) -> Self: ...
    def predict(self, /, X: list[str]) -> onp.Array1D[np.float64]: ...

# an array-like that is not a list, such as a series of pandas
class _Series:
    def __len__(self, /) -> int: ...
    def __array__(self, /) -> onp.Array1D[np.float64]: ...

X: onp.Array2D[np.float64]
y: onp.Array1D[np.float64]
y_int: onp.Array1D[np.int64]
y_pred: onp.Array1D[np.float64]
series: _Series
y_list: list[float]
y_pred_list: list[float]
reg: _Regressor
# the same for data that is not numeric
texts: list[str]
text_reg: _TextRegressor

ax: Axes
figure: Figure
# arguments for matplotlib that are kept in a variable
style: Mapping[str, str]
random_state: np.random.RandomState
rng: np.random.Generator

display: PredictionErrorDisplay

###
# the constructor

assert_type(PredictionErrorDisplay(y_true=y, y_pred=y_pred), PredictionErrorDisplay)
assert_type(PredictionErrorDisplay(y_true=y_int, y_pred=series), PredictionErrorDisplay)
assert_type(PredictionErrorDisplay(y_true=series, y_pred=y_int), PredictionErrorDisplay)

PredictionErrorDisplay(y_true=y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
PredictionErrorDisplay(y_pred=y_pred)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
PredictionErrorDisplay(y, y_pred)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
PredictionErrorDisplay(y_true=None, y_pred=y_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay(y_true=y, y_pred=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the residuals of a list cannot be computed
PredictionErrorDisplay(y_true=[3, -0.5, 2, 7], y_pred=y_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay(y_true=y, y_pred=[2.5, 0.0, 2, 8])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the attributes

assert_type(display.y_true, onp.Array1D[Any] | Any)
assert_type(display.y_pred, onp.Array1D[Any] | Any)
assert_type(display.line_, Line2D)
assert_type(display.scatter_, PathCollection)
assert_type(display.ax_, Axes)
assert_type(display.figure_, Figure)

no_targets: int = display.y_true  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
no_predictions: int = display.y_pred  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
# this is only there in the documentation
display.errors_lines_  # type: ignore[attr-defined]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # pyrefly: ignore[missing-attribute]

###
# plot

assert_type(display.plot(), PredictionErrorDisplay)
assert_type(display.plot(ax), PredictionErrorDisplay)
assert_type(display.plot(None, kind="residual_vs_predicted", scatter_kwargs=None, line_kwargs=None), PredictionErrorDisplay)
assert_type(display.plot(ax=ax, kind="actual_vs_predicted", scatter_kwargs=style, line_kwargs=style), PredictionErrorDisplay)
assert_type(
    display.plot(scatter_kwargs={"color": "red", "alpha": 0.5}, line_kwargs={"color": "red", "lw": 2}), PredictionErrorDisplay
)

display.plot(ax, "actual_vs_predicted")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
display.plot(figure)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(kind="predicted_vs_actual")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(kind=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(scatter_kwargs=[{"alpha": 0.5}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
display.plot(line_kwargs=[{"color": "red"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# from_estimator

assert_type(PredictionErrorDisplay.from_estimator(reg, X, y), PredictionErrorDisplay)
assert_type(PredictionErrorDisplay.from_estimator(reg, X, y_list), PredictionErrorDisplay)
assert_type(
    PredictionErrorDisplay.from_estimator(
        reg, X, y, kind="residual_vs_predicted", subsample=None, random_state=None, ax=None, scatter_kwargs=None, line_kwargs=None
    ),
    PredictionErrorDisplay,
)
# a number of samples or a fraction of them
assert_type(PredictionErrorDisplay.from_estimator(reg, X, y, subsample=50, random_state=0), PredictionErrorDisplay)
assert_type(
    PredictionErrorDisplay.from_estimator(
        reg, X, y, subsample=0.5, scatter_kwargs={"color": "red", "alpha": 0.5}, line_kwargs={"color": "red", "lw": 2}
    ),
    PredictionErrorDisplay,
)
# what `X` can be is up to the estimator
assert_type(
    PredictionErrorDisplay.from_estimator(
        estimator=text_reg,
        X=texts,
        y=y_int,
        kind="actual_vs_predicted",
        subsample=np.float32(0.5),
        random_state=random_state,
        ax=ax,
        scatter_kwargs=style,
        line_kwargs=style,
    ),
    PredictionErrorDisplay,
)

PredictionErrorDisplay.from_estimator(reg, X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
PredictionErrorDisplay.from_estimator(reg, X, y, "actual_vs_predicted")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
PredictionErrorDisplay.from_estimator("reg", X, y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_estimator(reg, X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_estimator(reg, X, [[3, -0.5], [2, 7]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_estimator(reg, X, ["low", "high"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_estimator(reg, X, y, kind="predicted_vs_actual")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_estimator(reg, X, y, kind=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_estimator(reg, X, y, subsample="half")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_estimator(reg, X, y, random_state=rng)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_estimator(reg, X, y, ax=figure)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_estimator(reg, X, y, scatter_kwargs=[{"alpha": 0.5}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_estimator(reg, X, y, line_kwargs=[{"color": "red"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# from_predictions

assert_type(PredictionErrorDisplay.from_predictions(y, y_pred), PredictionErrorDisplay)
assert_type(PredictionErrorDisplay.from_predictions(y_list, y_pred), PredictionErrorDisplay)
assert_type(PredictionErrorDisplay.from_predictions(y, y_pred_list), PredictionErrorDisplay)
# NOTE: The default `kind` subtracts the targets from each other, which raises a `TypeError` if both are lists.
assert_type(
    PredictionErrorDisplay.from_predictions([3, -0.5, 2, 7], [2.5, 0.0, 2, 8], kind="actual_vs_predicted"), PredictionErrorDisplay
)
assert_type(
    PredictionErrorDisplay.from_predictions(
        y, y_pred, kind="residual_vs_predicted", subsample=None, random_state=None, ax=None, scatter_kwargs=None, line_kwargs=None
    ),
    PredictionErrorDisplay,
)
assert_type(PredictionErrorDisplay.from_predictions(y, y_pred, subsample=50, random_state=0), PredictionErrorDisplay)
assert_type(
    PredictionErrorDisplay.from_predictions(
        y, y_pred, subsample=0.5, scatter_kwargs={"color": "red", "alpha": 0.5}, line_kwargs={"color": "red", "lw": 2}
    ),
    PredictionErrorDisplay,
)
assert_type(
    PredictionErrorDisplay.from_predictions(
        y_true=y_int,
        y_pred=series,
        kind="actual_vs_predicted",
        subsample=np.float32(0.5),
        random_state=random_state,
        ax=ax,
        scatter_kwargs=style,
        line_kwargs=style,
    ),
    PredictionErrorDisplay,
)

PredictionErrorDisplay.from_predictions(y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
PredictionErrorDisplay.from_predictions(y, y_pred, "actual_vs_predicted")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
PredictionErrorDisplay.from_predictions(None, y_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_predictions([[3, -0.5], [2, 7]], y_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_predictions(y, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_predictions(y, [[2.5, 0.0], [2, 8]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_predictions(["low", "high"], y_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_predictions(y, ["low", "high"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_predictions(y, y_pred, kind="predicted_vs_actual")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_predictions(y, y_pred, kind=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_predictions(y, y_pred, subsample="half")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_predictions(y, y_pred, random_state=rng)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_predictions(y, y_pred, ax=figure)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_predictions(y, y_pred, scatter_kwargs=[{"alpha": 0.5}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PredictionErrorDisplay.from_predictions(y, y_pred, line_kwargs=[{"color": "red"}])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
