from collections.abc import Mapping
from typing import Any, Literal, Self, overload, override, type_check_only

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sklearn._typing import Bool, Estimator, Label, ToLabel1D
from sklearn.utils._plotting import _BinaryClassifierCurveDisplayMixin, _CurveKwargs

# The rates of a curve
type _Curve = onp.Array1D[np.float64]
# The rates of the one curve that is passed to the constructor
# NOTE: This has to be an array. A list is taken for several curves.
type _ToCurve = onp.Array1D[npc.floating | npc.integer]

###

# NOTE: A display holds one curve, or a list of curves. `from_estimator` and `from_predictions` give one curve, and that is
# how the attributes are annotated. `from_cv_results` gives a list, for which there is the class below. The `Any` is for a
# display that was created by hand from something else: from lists of curves, or without a `roc_auc` or a `name`, which are
# `None` then.
class RocCurveDisplay(_BinaryClassifierCurveDisplayMixin):
    fpr: _Curve | Any
    tpr: _Curve | Any
    roc_auc: float | Any
    name: str | Any
    pos_label: Label | None

    # NOTE: These are set by `plot`, which the class methods call.
    line_: Line2D | Any
    chance_level_: Line2D | None
    ax_: Axes
    # NOTE: This is a `SubFigure` if the axes are in one.
    figure_: Figure

    @overload  # one curve
    def __init__(
        self,
        /,
        *,
        fpr: _ToCurve,
        tpr: _ToCurve,
        roc_auc: float | None = None,
        name: str | None = None,
        pos_label: Label | None = None,
    ) -> None: ...
    @overload  # several curves
    def __init__(
        self,
        /,
        *,
        fpr: list[_Curve],
        tpr: list[_Curve],
        roc_auc: list[float] | None = None,
        name: str | list[str] | None = None,
        pos_label: Label | None = None,
    ) -> None: ...

    # NOTE: This returns the `fpr`, the `tpr`, the `roc_auc` and the `name` as lists.
    @override
    def _validate_plot_params(  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # pyrefly: ignore[bad-override]  # ty: ignore[incompatible-method-override]
        self, /, *, ax: Axes | None, name: str | list[str] | None
    ) -> tuple[list[_Curve], list[_Curve], list[float] | None, list[str] | None]: ...

    #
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
    # NOTE: `X` is only passed on to the estimator, so its type is up to that. For a pipeline it can e.g. be a list of texts.
    @classmethod
    def from_estimator(
        cls,
        /,
        estimator: Estimator,
        X: Any,
        y: ToLabel1D,
        *,
        sample_weight: onp.ToFloat1D | None = None,
        drop_intermediate: Bool = True,
        response_method: Literal["predict_proba", "decision_function", "auto"] = "auto",
        pos_label: Label | None = None,
        name: str | None = None,
        ax: Axes | None = None,
        curve_kwargs: Mapping[str, Any] | None = None,
        plot_chance_level: Bool = False,
        chance_level_kw: Mapping[str, Any] | None = None,
        despine: Bool = False,
    ) -> Self: ...
    @classmethod
    def from_predictions(
        cls,
        /,
        y_true: ToLabel1D,
        y_score: onp.ToFloat1D,
        *,
        sample_weight: onp.ToFloat1D | None = None,
        drop_intermediate: Bool = True,
        pos_label: Label | None = None,
        name: str | None = None,
        ax: Axes | None = None,
        curve_kwargs: Mapping[str, Any] | None = None,
        plot_chance_level: Bool = False,
        chance_level_kw: Mapping[str, Any] | None = None,
        despine: Bool = False,
    ) -> Self: ...
    # NOTE: The results are the `dict` that `cross_validate(..., return_estimator=True, return_indices=True)` returns.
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
        ax: Axes | None = None,
        name: str | list[str] | None = None,
        curve_kwargs: _CurveKwargs | None = None,
        plot_chance_level: Bool = False,
        chance_level_kwargs: Mapping[str, Any] | None = None,
        despine: Bool = False,
    ) -> _MultiFoldRocCurveDisplay: ...

# NOTE: This is what `RocCurveDisplay.from_cv_results` returns: a display with a list of curves, one for each fold. It only
# exists while type-checking. At runtime it is a `RocCurveDisplay` like the others, or an instance of the subclass on which
# the method is called, which cannot be expressed together with the lists.
@type_check_only
class _MultiFoldRocCurveDisplay(RocCurveDisplay):
    fpr: list[_Curve]  # pyrefly: ignore[bad-override-mutable-attribute]  # ty: ignore[incompatible-mutable-override]
    tpr: list[_Curve]  # pyrefly: ignore[bad-override-mutable-attribute]  # ty: ignore[incompatible-mutable-override]
    roc_auc: list[float]  # pyrefly: ignore[bad-override-mutable-attribute]  # ty: ignore[incompatible-mutable-override]
    name: str | list[str] | None
    # NOTE: If there is only one fold, this is the line itself.
    line_: list[Line2D]  # pyrefly: ignore[bad-override-mutable-attribute]  # ty: ignore[incompatible-mutable-override]
