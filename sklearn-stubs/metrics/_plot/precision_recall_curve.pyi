from collections.abc import Mapping
from typing import Any, Literal, Self, overload, override, type_check_only
from typing_extensions import deprecated

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sklearn._typing import Bool, Estimator, Label, ToLabel1D
from sklearn.utils._plotting import _BinaryClassifierCurveDisplayMixin, _CurveKwargs

# The precisions or the recalls of a curve
type _Curve = onp.Array1D[np.float64]
# Those of the one curve that is passed to the constructor
# NOTE: This has to be an array. A list is taken for several curves.
type _ToCurve = onp.Array1D[npc.floating | npc.integer]

###

# NOTE: A display holds one curve, or a list of curves. `from_estimator` and `from_predictions` give one curve, and that is
# how the attributes are annotated. `from_cv_results` gives a list, for which there is the class below. The `Any` is for a
# display that was created by hand from something else: from lists of curves, or without the `average_precision`, the `name`
# or the `prevalence_pos_label`, which are `None` then.
# NOTE: The matplotlib arguments can still be passed as `**kwargs` until scikit-learn 1.11, if there are no `curve_kwargs`.
# Hence the overloads. `from_cv_results` has never accepted them.
class PrecisionRecallDisplay(_BinaryClassifierCurveDisplayMixin):
    precision: _Curve | Any
    recall: _Curve | Any
    average_precision: float | Any
    name: str | Any
    pos_label: Label | None
    prevalence_pos_label: float | Any

    # NOTE: These are set by `plot`, which the class methods call. There is a chance level for each of the curves.
    line_: Line2D | Any
    chance_level_: Line2D | Any | None
    ax_: Axes
    # NOTE: This is a `SubFigure` if the axes are in one.
    figure_: Figure

    @overload  # one curve
    def __init__(
        self,
        /,
        precision: _ToCurve,
        recall: _ToCurve,
        *,
        average_precision: float | None = None,
        name: str | None = None,
        pos_label: Label | None = None,
        prevalence_pos_label: float | None = None,
    ) -> None: ...
    @overload  # several curves
    def __init__(
        self,
        /,
        precision: list[_Curve],
        recall: list[_Curve],
        *,
        average_precision: list[float] | None = None,
        name: str | list[str] | None = None,
        pos_label: Label | None = None,
        prevalence_pos_label: list[float] | None = None,
    ) -> None: ...

    # NOTE: This returns the `precision`, the `recall`, the `average_precision`, the `name` and the `prevalence_pos_label` as
    # lists.
    @override
    def _validate_plot_params(  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
        self, /, *, ax: Axes | None, name: str | list[str] | None
    ) -> tuple[list[_Curve], list[_Curve], list[float] | None, list[str] | None, list[float] | None]: ...

    #
    @overload
    def plot(
        self,
        /,
        ax: Axes | None = None,
        *,
        name: str | list[str] | None = None,
        curve_kwargs: _CurveKwargs | None = None,
        plot_chance_level: Bool = False,
        chance_level_kw: Mapping[str, Any] | None = None,
        despine: Bool = False,
    ) -> Self: ...
    @overload
    @deprecated(
        "`**kwargs` is deprecated and will be removed in 1.11. "
        "Pass all matplotlib arguments to `curve_kwargs` as a dictionary instead."
    )
    def plot(
        self,
        /,
        ax: Axes | None = None,
        *,
        name: str | list[str] | None = None,
        curve_kwargs: None = None,
        plot_chance_level: Bool = False,
        chance_level_kw: Mapping[str, Any] | None = None,
        despine: Bool = False,
        **kwargs: Any,
    ) -> Self: ...

    # NOTE: `X` is only passed on to the estimator, so its type is up to that. For a pipeline it can e.g. be a list of texts.
    @overload
    @classmethod
    def from_estimator(
        cls,
        /,
        estimator: Estimator,
        X: Any,
        y: ToLabel1D,
        *,
        sample_weight: onp.ToFloat1D | None = None,
        drop_intermediate: Bool = False,
        response_method: Literal["predict_proba", "decision_function", "auto"] = "auto",
        pos_label: Label | None = None,
        name: str | None = None,
        ax: Axes | None = None,
        curve_kwargs: Mapping[str, Any] | None = None,
        plot_chance_level: Bool = False,
        chance_level_kw: Mapping[str, Any] | None = None,
        despine: Bool = False,
    ) -> Self: ...
    @overload
    @classmethod
    @deprecated(
        "`**kwargs` is deprecated and will be removed in 1.11. "
        "Pass all matplotlib arguments to `curve_kwargs` as a dictionary instead."
    )
    def from_estimator(
        cls,
        /,
        estimator: Estimator,
        X: Any,
        y: ToLabel1D,
        *,
        sample_weight: onp.ToFloat1D | None = None,
        drop_intermediate: Bool = False,
        response_method: Literal["predict_proba", "decision_function", "auto"] = "auto",
        pos_label: Label | None = None,
        name: str | None = None,
        ax: Axes | None = None,
        curve_kwargs: None = None,
        plot_chance_level: Bool = False,
        chance_level_kw: Mapping[str, Any] | None = None,
        despine: Bool = False,
        **kwargs: Any,
    ) -> Self: ...

    #
    @overload
    @classmethod
    def from_predictions(
        cls,
        /,
        y_true: ToLabel1D,
        y_score: onp.ToFloat1D,
        *,
        sample_weight: onp.ToFloat1D | None = None,
        drop_intermediate: Bool = False,
        pos_label: Label | None = None,
        name: str | None = None,
        ax: Axes | None = None,
        curve_kwargs: Mapping[str, Any] | None = None,
        plot_chance_level: Bool = False,
        chance_level_kw: Mapping[str, Any] | None = None,
        despine: Bool = False,
    ) -> Self: ...
    @overload
    @classmethod
    @deprecated(
        "`**kwargs` is deprecated and will be removed in 1.11. "
        "Pass all matplotlib arguments to `curve_kwargs` as a dictionary instead."
    )
    def from_predictions(
        cls,
        /,
        y_true: ToLabel1D,
        y_score: onp.ToFloat1D,
        *,
        sample_weight: onp.ToFloat1D | None = None,
        drop_intermediate: Bool = False,
        pos_label: Label | None = None,
        name: str | None = None,
        ax: Axes | None = None,
        curve_kwargs: None = None,
        plot_chance_level: Bool = False,
        chance_level_kw: Mapping[str, Any] | None = None,
        despine: Bool = False,
        **kwargs: Any,
    ) -> Self: ...

    # NOTE: The results are the `dict` that `cross_validate(..., return_estimator=True, return_indices=True)` returns. The `y`
    # is documented as an array-like, but a list raises an `AttributeError` in scikit-learn 1.10.0.
    @classmethod
    def from_cv_results(
        cls,
        /,
        cv_results: Mapping[str, Any],
        X: Any,
        y: ToLabel1D,
        *,
        sample_weight: onp.ToFloat1D | None = None,
        drop_intermediate: Bool = True,
        response_method: Literal["predict_proba", "decision_function", "auto"] = "auto",
        pos_label: Label | None = None,
        name: str | list[str] | None = None,
        ax: Axes | None = None,
        curve_kwargs: _CurveKwargs | None = None,
        plot_chance_level: Bool = False,
        chance_level_kwargs: Mapping[str, Any] | None = None,
        despine: Bool = False,
    ) -> _MultiFoldPrecisionRecallDisplay: ...

# NOTE: This is what `PrecisionRecallDisplay.from_cv_results` returns: a display with a list of curves, one for each fold. It
# only exists while type-checking. At runtime it is a `PrecisionRecallDisplay` like the others, or an instance of the
# subclass on which the method is called, which cannot be expressed together with the lists.
@type_check_only
class _MultiFoldPrecisionRecallDisplay(PrecisionRecallDisplay):
    precision: list[_Curve]  # pyrefly: ignore[bad-override-mutable-attribute]  # ty: ignore[incompatible-mutable-override]
    recall: list[_Curve]  # pyrefly: ignore[bad-override-mutable-attribute]  # ty: ignore[incompatible-mutable-override]
    average_precision: list[float]  # pyrefly: ignore[bad-override-mutable-attribute]  # ty: ignore[incompatible-mutable-override]
    name: str | list[str] | None
    prevalence_pos_label: list[float]  # pyrefly: ignore[bad-override-mutable-attribute]  # ty: ignore[incompatible-mutable-override]
    # NOTE: If there is only one fold, these are the line and the chance level themselves.
    line_: list[Line2D]  # pyrefly: ignore[bad-override-mutable-attribute]  # ty: ignore[incompatible-mutable-override]
    chance_level_: list[Line2D] | None  # pyrefly: ignore[bad-override-mutable-attribute]  # ty: ignore[incompatible-mutable-override]
