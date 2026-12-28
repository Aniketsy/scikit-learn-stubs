from _typeshed import MaybeNone
from collections.abc import Mapping
from typing import Any, Literal, Self, overload
from typing_extensions import deprecated

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from sklearn._typing import Bool, Estimator, Label, ToLabel1D
from sklearn.utils._plotting import _BinaryClassifierCurveDisplayMixin

# The error rates of the curve. They have to be an array of floats, because the precision of their dtype is looked up.
type _ToCurve = onp.Array1D[npc.floating]

###
# NOTE: The matplotlib arguments can still be passed as `**kwargs` until scikit-learn 1.12, if there are no `curve_kwargs`.
# Hence the overloads.

class DetCurveDisplay(_BinaryClassifierCurveDisplayMixin):
    # NOTE: The class methods set these to `float64` arrays and to a `str`. The `Any` is for the other dtypes that the
    # constructor accepts, and the name is only `None` for a display that was created without one.
    fpr: onp.Array1D[np.float64] | Any
    fnr: onp.Array1D[np.float64] | Any
    name: str | MaybeNone
    pos_label: Label | None

    # NOTE: These are set by `plot`, which the class methods call.
    line_: Line2D
    ax_: Axes
    # NOTE: This is a `SubFigure` if the axes are in one.
    figure_: Figure

    @overload
    def __init__(
        self,
        /,
        *,
        fpr: _ToCurve,
        fnr: _ToCurve,
        name: str | None = None,
        pos_label: Label | None = None,
        estimator_name: Literal["deprecated"] = "deprecated",
    ) -> None: ...
    @overload
    @deprecated("`estimator_name` is deprecated in 1.10 and will be removed in 1.12. Use `name` instead.")
    def __init__(
        self, /, *, fpr: _ToCurve, fnr: _ToCurve, name: None = None, pos_label: Label | None = None, estimator_name: str | None
    ) -> None: ...

    # NOTE: `X` is only passed on to the estimator, so its type is up to that.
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
        drop_intermediate: Bool = True,
        response_method: Literal["predict_proba", "decision_function", "auto"] = "auto",
        pos_label: Label | None = None,
        name: str | None = None,
        ax: Axes | None = None,
        curve_kwargs: Mapping[str, Any] | None = None,
    ) -> Self: ...
    @overload
    @classmethod
    @deprecated(
        "`**kwargs` is deprecated and will be removed in 1.12. "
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
        drop_intermediate: Bool = True,
        response_method: Literal["predict_proba", "decision_function", "auto"] = "auto",
        pos_label: Label | None = None,
        name: str | None = None,
        ax: Axes | None = None,
        curve_kwargs: None = None,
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
        drop_intermediate: Bool = True,
        pos_label: Label | None = None,
        name: str | None = None,
        ax: Axes | None = None,
        curve_kwargs: Mapping[str, Any] | None = None,
    ) -> Self: ...
    @overload
    @classmethod
    @deprecated(
        "`**kwargs` is deprecated and will be removed in 1.12. "
        "Pass all matplotlib arguments to `curve_kwargs` as a dictionary instead."
    )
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
        curve_kwargs: None = None,
        **kwargs: Any,
    ) -> Self: ...

    #
    @overload
    def plot(
        self, /, ax: Axes | None = None, *, name: str | None = None, curve_kwargs: Mapping[str, Any] | None = None
    ) -> Self: ...
    @overload
    @deprecated(
        "`**kwargs` is deprecated and will be removed in 1.12. "
        "Pass all matplotlib arguments to `curve_kwargs` as a dictionary instead."
    )
    def plot(self, /, ax: Axes | None = None, *, name: str | None = None, curve_kwargs: None = None, **kwargs: Any) -> Self: ...
