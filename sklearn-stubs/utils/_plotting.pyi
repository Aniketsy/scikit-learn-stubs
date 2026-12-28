from collections.abc import Callable, Mapping
from typing import Any, Literal, overload

import optype.numpy as onp
import optype.numpy.compat as npc
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from sklearn._typing import Bool, Estimator, Label, ToLabel1D

# The keyword arguments for the `plot` method of the axes: for all curves, or in a list for each of the curves
# NOTE: A list is invariant, so a list of `Mapping` would reject a `list[dict[str, str]]` that is kept in a variable.
type _CurveKwargs = Mapping[str, Any] | list[dict[str, Any]]

###

# NOTE: This is the base class of the displays that plot the curves of a binary classifier.
class _BinaryClassifierCurveDisplayMixin:
    # NOTE: This returns the axes, their figure, and the `name` that it was given, or else the one of the display.
    def _validate_plot_params(
        self, /, *, ax: Axes | None = None, name: str | list[str] | None = None
    ) -> tuple[Axes, Figure, str | list[str] | None]: ...
    # NOTE: This returns the scores of the positive class, the label of that class, and the name for the curve.
    @classmethod
    def _validate_and_get_response_values(
        cls,
        /,
        estimator: Estimator,
        X: Any,
        y: ToLabel1D,
        *,
        response_method: Literal["predict_proba", "decision_function", "auto"] = "auto",
        pos_label: Label | None = None,
        name: str | None = None,
    ) -> tuple[onp.Array1D[npc.floating], Label, str]: ...
    @classmethod
    def _validate_from_predictions_params(
        cls,
        /,
        y_true: ToLabel1D,
        y_pred: onp.ToFloat1D,
        *,
        sample_weight: onp.ToFloat1D | None = None,
        pos_label: Label | None = None,
        name: str | None = None,
    ) -> tuple[Label, str]: ...
    @classmethod
    def _validate_from_cv_results_params(
        cls, /, cv_results: Mapping[str, Any], X: Any, y: ToLabel1D, *, sample_weight: onp.ToFloat1D | None
    ) -> None: ...
    # NOTE: The `dict` holds the metric of each curve as the "metric", or their "mean" and "std" if the curves share the
    # same keyword arguments.
    @staticmethod
    def _get_legend_metric(
        curve_kwargs: _CurveKwargs | None, n_curves: int, metric: list[float] | None
    ) -> tuple[list[float] | list[None] | None, dict[str, Any]]: ...
    @staticmethod
    def _get_legend_label(curve_legend_metric: float | None, curve_name: str | None, legend_metric_name: str) -> str | None: ...
    @staticmethod
    def _validate_curve_kwargs(
        n_curves: int,
        name: str | list[str] | None,
        legend_metric: Mapping[str, Any],
        legend_metric_name: str,
        curve_kwargs: _CurveKwargs | None,
        default_curve_kwargs: dict[str, Any] | None = None,
        default_multi_curve_kwargs: Mapping[str, Any] | None = None,
        removed_version: str = "1.9",
        **kwargs: Any,
    ) -> list[dict[str, Any]]: ...

###
# These are used by all displays, also by those of the other modules.

# NOTE: The `scoring` is the name of a scorer, or a function, whose `__name__` is used.
def _validate_score_name(score_name: str | None, scoring: str | Callable[..., object] | None, negate_score: Bool) -> str: ...
def _interval_max_min_ratio(data: onp.ToFloat1D) -> npc.floating: ...
def _validate_style_kwargs(default_style_kwargs: dict[str, Any], user_style_kwargs: Mapping[str, Any]) -> dict[str, Any]: ...
def _despine(ax: Axes) -> None: ...
def _deprecate_estimator_name(estimator_name: str | None, name: str | None, version: str) -> str | None: ...

# NOTE: Only a `list` is returned as it is. A tuple or an array becomes the one item of a list.
@overload
def _convert_to_list_leaving_none(param: None) -> None: ...  # pyright: ignore[reportOverlappingOverload]
@overload
def _convert_to_list_leaving_none[T](param: list[T]) -> list[T]: ...
@overload
def _convert_to_list_leaving_none[T](param: T) -> list[T]: ...

#
def _check_param_lengths(
    required: Mapping[str, list[Any]], optional: Mapping[str, list[Any] | None], class_name: str
) -> None: ...
