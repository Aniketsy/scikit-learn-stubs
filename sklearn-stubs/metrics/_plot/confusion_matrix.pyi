from _typeshed import MaybeNone
from collections.abc import Mapping
from typing import Any, Literal, Self

import optype.numpy as onp
import optype.numpy.compat as npc
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from matplotlib.image import AxesImage

from sklearn._typing import Bool, Estimator, Float, ToLabel1D

# The counts, or the fractions that `normalize` turns them into
# NOTE: This has to be an array. A list of lists or a dataframe cannot be plotted.
type _Matrix = onp.Array2D[npc.floating | npc.integer]

type _Normalize = Literal["true", "pred", "all"]
type _Rotation = Literal["vertical", "horizontal"] | Float

###

class ConfusionMatrixDisplay:
    confusion_matrix: _Matrix
    # NOTE: The class methods set this to an array of the labels in the data, unless they are given `labels` or
    # `display_labels`, which are kept as they are. It is `None` for a display that was created without it.
    display_labels: onp.Array1D[Any] | Any

    # NOTE: These are set by `plot`, which the class methods call.
    im_: AxesImage
    # NOTE: This holds the `matplotlib.text.Text` of each cell. It is only `None` if `include_values` is false, which is why
    # type-checkers are not told to look out for it. The dtype is `object_`, but pyrefly would then take the items for
    # objects without attributes.
    text_: onp.Array2D[Any] | MaybeNone
    ax_: Axes
    # NOTE: This is a `SubFigure` if the axes are in one.
    figure_: Figure

    def __init__(self, /, confusion_matrix: _Matrix, *, display_labels: ToLabel1D | None = None) -> None: ...
    def plot(
        self,
        /,
        *,
        include_values: Bool = True,
        cmap: str | Colormap = "viridis",
        xticks_rotation: _Rotation = "horizontal",
        values_format: str | None = None,
        ax: Axes | None = None,
        colorbar: Bool = True,
        im_kw: Mapping[str, Any] | None = None,
        text_kw: Mapping[str, Any] | None = None,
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
        labels: ToLabel1D | None = None,
        sample_weight: onp.ToFloat1D | None = None,
        normalize: _Normalize | None = None,
        display_labels: ToLabel1D | None = None,
        include_values: Bool = True,
        xticks_rotation: _Rotation = "horizontal",
        values_format: str | None = None,
        cmap: str | Colormap = "viridis",
        ax: Axes | None = None,
        colorbar: Bool = True,
        im_kw: Mapping[str, Any] | None = None,
        text_kw: Mapping[str, Any] | None = None,
    ) -> Self: ...
    @classmethod
    def from_predictions(
        cls,
        /,
        y_true: ToLabel1D,
        y_pred: ToLabel1D,
        *,
        labels: ToLabel1D | None = None,
        sample_weight: onp.ToFloat1D | None = None,
        normalize: _Normalize | None = None,
        display_labels: ToLabel1D | None = None,
        include_values: Bool = True,
        xticks_rotation: _Rotation = "horizontal",
        values_format: str | None = None,
        cmap: str | Colormap = "viridis",
        ax: Axes | None = None,
        colorbar: Bool = True,
        im_kw: Mapping[str, Any] | None = None,
        text_kw: Mapping[str, Any] | None = None,
    ) -> Self: ...
