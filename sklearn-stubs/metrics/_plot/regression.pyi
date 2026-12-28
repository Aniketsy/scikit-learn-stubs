from collections.abc import Mapping
from typing import Any, Literal, Self

import optype.numpy as onp
import optype.numpy.compat as npc
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sklearn._typing import Estimator, Float, ToRandomState

type _Kind = Literal["actual_vs_predicted", "residual_vs_predicted"]

# The targets of a display that is created by hand: an array, or e.g. a series of pandas, but not a list. A list has no
# `-`, which the residuals are computed with.
type _ToArray1D = onp.CanArrayND[npc.floating | npc.integer]

###

class PredictionErrorDisplay:
    # NOTE: These are the targets as they were passed, which is an array in most cases. The `Any` is for the others.
    y_true: onp.Array1D[Any] | Any
    y_pred: onp.Array1D[Any] | Any

    # NOTE: These are set by `plot`, which the class methods call. The `errors_lines_` of the documentation is never set.
    line_: Line2D
    scatter_: PathCollection
    ax_: Axes
    # NOTE: This is a `SubFigure` if the axes are in one.
    figure_: Figure

    def __init__(self, /, *, y_true: _ToArray1D, y_pred: _ToArray1D) -> None: ...
    def plot(
        self,
        /,
        ax: Axes | None = None,
        *,
        kind: _Kind = "residual_vs_predicted",
        scatter_kwargs: Mapping[str, Any] | None = None,
        line_kwargs: Mapping[str, Any] | None = None,
    ) -> Self: ...
    # NOTE: `X` is only passed on to the estimator, so its type is up to that.
    @classmethod
    def from_estimator(
        cls,
        /,
        estimator: Estimator,
        X: Any,
        y: onp.ToFloat1D,
        *,
        kind: _Kind = "residual_vs_predicted",
        subsample: Float | None = 1_000,
        random_state: ToRandomState | None = None,
        ax: Axes | None = None,
        scatter_kwargs: Mapping[str, Any] | None = None,
        line_kwargs: Mapping[str, Any] | None = None,
    ) -> Self: ...
    # NOTE: Two lists raise a `TypeError`, unless `kind="actual_vs_predicted"`. One of them can be a list.
    @classmethod
    def from_predictions(
        cls,
        /,
        y_true: onp.ToFloat1D,
        y_pred: onp.ToFloat1D,
        *,
        kind: _Kind = "residual_vs_predicted",
        subsample: Float | None = 1_000,
        random_state: ToRandomState | None = None,
        ax: Axes | None = None,
        scatter_kwargs: Mapping[str, Any] | None = None,
        line_kwargs: Mapping[str, Any] | None = None,
    ) -> Self: ...
