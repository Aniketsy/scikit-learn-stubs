from collections.abc import Callable
from typing import Any, Literal, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from sklearn._typing import Bool, Float, Int, Label, Sparse, ToFloat1D2D, ToLabel1D, ToLabel1DOrIndicator

type _Average = Literal["micro", "macro", "samples", "weighted"]

# The dtypes of the numbers
type _Number = npc.floating | npc.integer | np.bool
# The points of a curve, and the score of each class or of each label, which is what `average=None` returns
type _Float1D = onp.Array1D[np.float64]
# The thresholds of a curve: the distinct scores in decreasing order, with the dtype that the scores came with
type _Thresholds = onp.Array1D[_Number]
# The counts of `confusion_matrix_at_thresholds`
type _Counts = onp.Array1D[npc.floating]

###

def auc(x: onp.ToFloat1D, y: onp.ToFloat1D) -> float: ...

# NOTE: The targets are the labels of the samples with the score of the positive class, or with the scores of each class.
# Multilabel targets are a label indicator matrix with the scores of each label. The result is a `float`: the score, or its
# average over the classes or the labels. Only with `average=None` it is an array for multiclass and for multilabel
# targets, which holds the score of each class or of each label.
# NOTE: Unlike in the curves, `pos_label` cannot be `None` here.
@overload
def average_precision_score(
    y_true: ToLabel1DOrIndicator,
    y_score: ToFloat1D2D,
    *,
    average: _Average = "macro",
    pos_label: Label = 1,
    sample_weight: onp.ToFloat1D | None = None,
) -> float: ...
@overload
def average_precision_score(
    y_true: ToLabel1DOrIndicator,
    y_score: ToFloat1D2D,
    *,
    average: None,
    pos_label: Label = 1,
    sample_weight: onp.ToFloat1D | None = None,
) -> float | _Float1D: ...

# NOTE: Unlike the other curves, this one has no `*`, so that all of its parameters can be passed by position.
def det_curve(
    y_true: ToLabel1D,
    y_score: onp.ToFloat1D,
    pos_label: Label | None = None,
    sample_weight: onp.ToFloat1D | None = None,
    drop_intermediate: Bool = False,
) -> tuple[_Float1D, _Float1D, _Float1D]: ...

# NOTE: `max_fpr` is a `float` here and in `roc_auc_score`, and not a `Float`. The partial AUC is computed from it, so that
# an `np.float32` would give an `np.float32`, which is not a `float`.
# NOTE: The labels have to be numbers or booleans here: there is no `pos_label` to tell which of two strings is positive.
def _binary_roc_auc_score(
    y_true: onp.ToFloat1D, y_score: onp.ToFloat1D, sample_weight: onp.ToFloat1D | None = None, max_fpr: float | None = None
) -> float: ...

# NOTE: The targets and the result are those of `average_precision_score`.
@overload
def roc_auc_score(
    y_true: ToLabel1DOrIndicator,
    y_score: ToFloat1D2D,
    *,
    average: _Average = "macro",
    sample_weight: onp.ToFloat1D | None = None,
    max_fpr: float | None = None,
    multi_class: Literal["raise", "ovr", "ovo"] = "raise",
    labels: ToLabel1D | None = None,
) -> float: ...
@overload
def roc_auc_score(
    y_true: ToLabel1DOrIndicator,
    y_score: ToFloat1D2D,
    *,
    average: None,
    sample_weight: onp.ToFloat1D | None = None,
    max_fpr: float | None = None,
    multi_class: Literal["raise", "ovr", "ovo"] = "raise",
    labels: ToLabel1D | None = None,
) -> float | _Float1D: ...

# NOTE: This one needs arrays: the labels in one dimension, a column of probabilities for each class, and the weights. With
# `multi_class="ovo"` it returns an array without dimensions, which `roc_auc_score` converts to a `float`.
def _multiclass_roc_auc_score(
    y_true: onp.Array1D[npc.floating | npc.integer | np.str_ | np.object_],
    y_score: onp.Array2D[npc.floating | npc.integer],
    labels: ToLabel1D | None,
    multi_class: Literal["ovr", "ovo"],
    average: Literal["micro", "macro", "weighted"] | None,
    sample_weight: onp.Array1D[_Number] | None,
) -> float | onp.Array0D[np.float64] | _Float1D: ...

###
# NOTE: The thresholds of a curve are the distinct scores, in decreasing order. `confusion_matrix_at_thresholds`,
# `precision_recall_curve` and `metric_at_thresholds` return them with the dtype of `y_score`, but `roc_curve` and
# `det_curve` as `float64`.

# NOTE: This returns the labels and the scores as arrays, sorted by decreasing score, with the dtypes that they came with.
# The weights are `float64`, unless they came as `float32`.
def _sort_inputs_and_compute_classification_thresholds(
    y_true: ToLabel1D, y_score: onp.ToFloat1D, sample_weight: onp.ToFloat1D | None = None
) -> tuple[
    onp.Array1D[_Number | np.str_ | np.object_],
    onp.Array1D[_Number],
    onp.Array1D[np.float32 | np.float64] | None,
    onp.Array1D[np.intp],
]: ...

# NOTE: The counts are `float64`. They only have the dtype of `y_score` if that is another dtype of floats and there are no
# sample weights.
# NOTE: Until scikit-learn 1.11, `pos_label` and `sample_weight` can also be passed by position, with a `FutureWarning`.
# That is not allowed here.
def confusion_matrix_at_thresholds(
    y_true: ToLabel1D, y_score: onp.ToFloat1D, *, pos_label: Label | None = None, sample_weight: onp.ToFloat1D | None = None
) -> tuple[_Counts, _Counts, _Counts, _Counts, _Thresholds]: ...
def precision_recall_curve(
    y_true: ToLabel1D,
    y_score: onp.ToFloat1D,
    *,
    pos_label: Label | None = None,
    sample_weight: onp.ToFloat1D | None = None,
    drop_intermediate: Bool = False,
) -> tuple[_Float1D, _Float1D, _Thresholds]: ...
def roc_curve(
    y_true: ToLabel1D,
    y_score: onp.ToFloat1D,
    *,
    pos_label: Label | None = None,
    sample_weight: onp.ToFloat1D | None = None,
    drop_intermediate: Bool = True,
) -> tuple[_Float1D, _Float1D, _Float1D]: ...

###
# NOTE: The ranking metrics take multilabel targets: a label indicator matrix, or for the discounted cumulative gain the
# true score of each label, and the predicted score of each label. Only `label_ranking_average_precision_score` and
# `label_ranking_loss` take a sparse indicator matrix.

def label_ranking_average_precision_score(
    y_true: onp.ToFloat2D | Sparse, y_score: onp.ToFloat2D, *, sample_weight: onp.ToFloat1D | None = None
) -> float: ...
def coverage_error(y_true: onp.ToFloat2D, y_score: onp.ToFloat2D, *, sample_weight: onp.ToFloat1D | None = None) -> float: ...
def label_ranking_loss(
    y_true: onp.ToFloat2D | Sparse, y_score: onp.ToFloat2D, *, sample_weight: onp.ToFloat1D | None = None
) -> float: ...

# NOTE: The private functions of the discounted cumulative gain need arrays. They return the gain of each sample.
def _dcg_sample_scores(
    y_true: onp.Array2D[_Number],
    y_score: onp.Array2D[npc.floating | npc.integer],
    k: Int | None = None,
    log_base: Float = 2,
    ignore_ties: Bool = False,
) -> _Float1D: ...
def _tie_averaged_dcg(
    y_true: onp.Array1D[_Number],
    y_score: onp.Array1D[npc.floating | npc.integer],
    discount_cumsum: onp.Array1D[npc.floating | npc.integer],
) -> np.float64: ...
def _check_dcg_target_type(y_true: onp.ToFloat2D | Sparse) -> None: ...
def dcg_score(
    y_true: onp.ToFloat2D,
    y_score: onp.ToFloat2D,
    *,
    k: Int | None = None,
    log_base: Float = 2,
    sample_weight: onp.ToFloat1D | None = None,
    ignore_ties: Bool = False,
) -> float: ...
def _ndcg_sample_scores(
    y_true: onp.Array2D[_Number],
    y_score: onp.Array2D[npc.floating | npc.integer],
    k: Int | None = None,
    ignore_ties: Bool = False,
) -> _Float1D: ...
def ndcg_score(
    y_true: onp.ToFloat2D,
    y_score: onp.ToFloat2D,
    *,
    k: Int | None = None,
    sample_weight: onp.ToFloat1D | None = None,
    ignore_ties: Bool = False,
) -> float: ...

###

def top_k_accuracy_score(
    y_true: ToLabel1D,
    y_score: ToFloat1D2D,
    *,
    k: Int = 2,
    normalize: Bool = True,
    sample_weight: onp.ToFloat1D | None = None,
    labels: ToLabel1D | None = None,
) -> float: ...

# NOTE: The shape and the dtype of the metric values depend on what `metric_func` returns. A number for each threshold
# gives one dimension, and e.g. a tuple of numbers gives two.
def metric_at_thresholds(
    y_true: ToLabel1D,
    y_score: onp.ToFloat1D,
    metric_func: Callable[..., object],
    *,
    sample_weight: onp.ToFloat1D | None = None,
    metric_params: dict[str, Any] | None = None,
) -> tuple[onp.ArrayND[Any], _Thresholds]: ...
