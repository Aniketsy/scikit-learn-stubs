from collections.abc import Container
from types import ModuleType
from typing import Any, Literal, overload
from typing_extensions import deprecated

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Bool, Float, Int, Label, Sparse, ToFloat1D2D, ToLabel1D, ToLabel1DOrIndicator, ToStr1D

type _YType = Literal["binary", "multiclass", "multilabel-indicator"]
type _Average = Literal["micro", "macro", "samples", "weighted", "binary"]
# NOTE: This is a `float`, and not a `Float`. The numpy scalars other than `np.float64` pass the validation, but they are
# then used as `np.nan`, because `_check_zero_division` only recognizes an `int` and a `float`.
type _ZeroDivision = Literal["warn"] | float

# The dtypes of the numbers
type _Number = npc.floating | npc.integer | np.bool
# The labels that `unique_labels` finds: sorted, and as `str_` if the targets hold strings with the `object_` dtype
type _Labels = onp.Array1D[_Number | np.str_]
# The targets as `_check_targets` returns them: the labels in one dimension with the dtype that they came with, or the
# label indicators as a CSR matrix (as a CSR array with `sklearn.set_config(sparse_interface="sparray")`)
type _Targets = onp.Array1D[_Number | np.str_ | np.object_] | sp.csr_matrix[_Number] | sp.csr_array[_Number]
# The score of each label, which is what `average=None` returns
type _Scores = onp.Array1D[np.float64]

###

def _check_zero_division(zero_division: _ZeroDivision) -> float: ...
def _check_targets(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    sample_weight: onp.ToFloat1D | None = None,
    xp: ModuleType | None = None,
    device: Any = None,
) -> tuple[_YType, _Labels, _Targets, _Targets, onp.Array1D[_Number] | None]: ...
def _one_hot_encoding_multiclass_target(
    y_true: ToLabel1DOrIndicator, labels: ToLabel1D | None, target_xp: ModuleType, target_device: Any
) -> tuple[onp.Array2D[np.int64], _Labels]: ...

# NOTE: `y_prob` has to be an array of floats here. It is returned with two dimensions, and with the same dtype.
def _validate_multiclass_probabilistic_prediction(
    y_true: ToLabel1DOrIndicator,
    y_prob: onp.Array1D[npc.floating] | onp.Array2D[npc.floating],
    sample_weight: onp.ToFloat1D | None,
    labels: ToLabel1D | None,
) -> tuple[onp.Array2D[np.int64], onp.Array2D[npc.floating]]: ...

###
# NOTE: The targets that are documented as a `1d array-like, or label indicator array / sparse matrix` are the labels of
# the samples, or for multilabel targets a label indicator matrix, which can be sparse.

def accuracy_score(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    normalize: Bool = True,
    sample_weight: onp.ToFloat1D | None = None,
) -> float: ...

# NOTE: The counts are `int64`. They are `float64` if the matrix is normalized, or if the sample weights are floats.
@overload
def confusion_matrix(
    y_true: ToLabel1D, y_pred: ToLabel1D, *, labels: ToLabel1D | None = None, sample_weight: None = None, normalize: None = None
) -> onp.Array2D[np.int64]: ...
@overload
def confusion_matrix(
    y_true: ToLabel1D,
    y_pred: ToLabel1D,
    *,
    labels: ToLabel1D | None = None,
    sample_weight: onp.ToFloat1D | None = None,
    normalize: Literal["true", "pred", "all"],
) -> onp.Array2D[np.float64]: ...
@overload
def confusion_matrix(
    y_true: ToLabel1D, y_pred: ToLabel1D, *, labels: ToLabel1D | None = None, sample_weight: onp.ToFloat1D, normalize: None = None
) -> onp.Array2D[np.int64 | np.float64]: ...

# NOTE: The dtype of the counts depends on the values. Without sample weights they are `int64`, but `float64` if none of
# the samples is predicted right. With sample weights they are `float64`, but `int64` for the weights of integers with
# multilabel targets and `samplewise=True`.
def multilabel_confusion_matrix(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    labels: ToLabel1D | None = None,
    samplewise: Bool = False,
) -> onp.Array3D[np.int64 | np.float64]: ...

# NOTE: If the score is undefined, `replace_undefined_by` is returned as it is. So it is a `float` here, and not a `Float`,
# so that the result is always a `float`. Its default is `np.nan`.
def cohen_kappa_score(
    y1: ToLabel1D,
    y2: ToLabel1D,
    *,
    labels: ToLabel1D | None = None,
    weights: Literal["linear", "quadratic"] | None = None,
    sample_weight: onp.ToFloat1D | None = None,
    replace_undefined_by: float = ...,
) -> float: ...

###
# NOTE: The functions that have an `average` return a `float`: the average over the labels. Only with `average=None` they
# return an array, which holds the score of each label.

# NOTE: Unlike the others, this one raises for `zero_division=np.nan`, which the annotation cannot tell.
@overload
def jaccard_score(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    labels: ToLabel1D | None = None,
    pos_label: Label | None = 1,
    average: _Average = "binary",
    sample_weight: onp.ToFloat1D | None = None,
    zero_division: _ZeroDivision = "warn",
) -> float: ...
@overload
def jaccard_score(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    labels: ToLabel1D | None = None,
    pos_label: Label | None = 1,
    average: None,
    sample_weight: onp.ToFloat1D | None = None,
    zero_division: _ZeroDivision = "warn",
) -> _Scores: ...

#
def matthews_corrcoef(y_true: ToLabel1D, y_pred: ToLabel1D, *, sample_weight: onp.ToFloat1D | None = None) -> float: ...
def zero_one_loss(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    normalize: Bool = True,
    sample_weight: onp.ToFloat1D | None = None,
) -> float: ...

#
@overload
def f1_score(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    labels: ToLabel1D | None = None,
    pos_label: Label | None = 1,
    average: _Average = "binary",
    sample_weight: onp.ToFloat1D | None = None,
    zero_division: _ZeroDivision = "warn",
) -> float: ...
@overload
def f1_score(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    labels: ToLabel1D | None = None,
    pos_label: Label | None = 1,
    average: None,
    sample_weight: onp.ToFloat1D | None = None,
    zero_division: _ZeroDivision = "warn",
) -> _Scores: ...

#
@overload
def fbeta_score(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    beta: Float,
    labels: ToLabel1D | None = None,
    pos_label: Label | None = 1,
    average: _Average = "binary",
    sample_weight: onp.ToFloat1D | None = None,
    zero_division: _ZeroDivision = "warn",
) -> float: ...
@overload
def fbeta_score(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    beta: Float,
    labels: ToLabel1D | None = None,
    pos_label: Label | None = 1,
    average: None,
    sample_weight: onp.ToFloat1D | None = None,
    zero_division: _ZeroDivision = "warn",
) -> _Scores: ...

# NOTE: These are called with the counts of each label, which are arrays.
def _prf_divide(
    numerator: onp.Array1D[_Number],
    denominator: onp.Array1D[_Number],
    metric: str,
    modifier: str,
    average: _Average | None,
    warn_for: Container[str],
    zero_division: _ZeroDivision = "warn",
) -> onp.Array1D[npc.floating]: ...
def _warn_prf(average: _Average | None, modifier: str, msg_start: str, result_size: int) -> None: ...

# NOTE: This returns the `labels` as they were passed, or `[pos_label]` with `average="binary"`.
def _check_set_wise_labels(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    average: _Average | None,
    labels: ToLabel1D | None,
    pos_label: Label | None,
    xp: ModuleType | None = None,
    device: Any = None,
) -> ToLabel1D | list[Label | None] | None: ...

# NOTE: Without an `average`, this warns that its default will change from `None` to "binary" in scikit-learn 1.12, hence
# the deprecated overload. The `support` is the number of samples of each label, which is `int64` or `float64`, see
# `multilabel_confusion_matrix`.
@overload
def precision_recall_fscore_support(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    beta: Float = 1.0,
    labels: ToLabel1D | None = None,
    pos_label: Label | None = 1,
    average: None,
    warn_for: list[str] | tuple[str, ...] | set[str] = ("precision", "recall", "f-score"),
    sample_weight: onp.ToFloat1D | None = None,
    zero_division: _ZeroDivision = "warn",
) -> tuple[_Scores, _Scores, _Scores, onp.Array1D[np.int64 | np.float64]]: ...
@overload
def precision_recall_fscore_support(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    beta: Float = 1.0,
    labels: ToLabel1D | None = None,
    pos_label: Label | None = 1,
    average: _Average,
    warn_for: list[str] | tuple[str, ...] | set[str] = ("precision", "recall", "f-score"),
    sample_weight: onp.ToFloat1D | None = None,
    zero_division: _ZeroDivision = "warn",
) -> tuple[float, float, float, None]: ...
@overload
@deprecated("The default value of `average` will change from None to 'binary' in 1.12.")
def precision_recall_fscore_support(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    beta: Float = 1.0,
    labels: ToLabel1D | None = None,
    pos_label: Label | None = 1,
    average: Literal["warn"] = "warn",
    warn_for: list[str] | tuple[str, ...] | set[str] = ("precision", "recall", "f-score"),
    sample_weight: onp.ToFloat1D | None = None,
    zero_division: _ZeroDivision = "warn",
) -> tuple[_Scores, _Scores, _Scores, onp.Array1D[np.int64 | np.float64]]: ...

# NOTE: Only binary targets are supported. A label indicator matrix and a sparse matrix are documented, but always raise.
# `replace_undefined_by` is `np.nan` (its default), 1.0, or a `dict` like `{"LR+": 1.0, "LR-": 1.0}`.
def class_likelihood_ratios(
    y_true: ToLabel1D,
    y_pred: ToLabel1D,
    *,
    labels: ToLabel1D | None = None,
    sample_weight: onp.ToFloat1D | None = None,
    replace_undefined_by: Float | dict[str, float] = ...,
) -> tuple[float, float]: ...

#
@overload
def precision_score(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    labels: ToLabel1D | None = None,
    pos_label: Label | None = 1,
    average: _Average = "binary",
    sample_weight: onp.ToFloat1D | None = None,
    zero_division: _ZeroDivision = "warn",
) -> float: ...
@overload
def precision_score(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    labels: ToLabel1D | None = None,
    pos_label: Label | None = 1,
    average: None,
    sample_weight: onp.ToFloat1D | None = None,
    zero_division: _ZeroDivision = "warn",
) -> _Scores: ...

#
@overload
def recall_score(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    labels: ToLabel1D | None = None,
    pos_label: Label | None = 1,
    average: _Average = "binary",
    sample_weight: onp.ToFloat1D | None = None,
    zero_division: _ZeroDivision = "warn",
) -> float: ...
@overload
def recall_score(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    labels: ToLabel1D | None = None,
    pos_label: Label | None = 1,
    average: None,
    sample_weight: onp.ToFloat1D | None = None,
    zero_division: _ZeroDivision = "warn",
) -> _Scores: ...

###

def balanced_accuracy_score(
    y_true: ToLabel1D, y_pred: ToLabel1D, *, sample_weight: onp.ToFloat1D | None = None, adjusted: Bool = False
) -> float: ...

# NOTE: The `dict` has a key for each label, which is the label as text or its name in `target_names`, and a key for each
# average, e.g. "macro avg". Their values are a `dict[str, float]` with the "precision", the "recall", the "f1-score" and
# the "support". There can also be an "accuracy", which is a `float`. Hence the `Any`.
@overload
def classification_report(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    labels: ToLabel1D | None = None,
    target_names: ToStr1D | None = None,
    sample_weight: onp.ToFloat1D | None = None,
    digits: Int = 2,
    output_dict: onp.ToJustFalse = False,
    zero_division: _ZeroDivision = "warn",
) -> str: ...
@overload
def classification_report(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    labels: ToLabel1D | None = None,
    target_names: ToStr1D | None = None,
    sample_weight: onp.ToFloat1D | None = None,
    digits: Int = 2,
    output_dict: onp.ToJustTrue,
    zero_division: _ZeroDivision = "warn",
) -> dict[str, Any]: ...
@overload
def classification_report(
    y_true: ToLabel1DOrIndicator | Sparse,
    y_pred: ToLabel1DOrIndicator | Sparse,
    *,
    labels: ToLabel1D | None = None,
    target_names: ToStr1D | None = None,
    sample_weight: onp.ToFloat1D | None = None,
    digits: Int = 2,
    output_dict: Bool,
    zero_division: _ZeroDivision = "warn",
) -> str | dict[str, Any]: ...

#
def hamming_loss(
    y_true: ToLabel1DOrIndicator | Sparse, y_pred: ToLabel1DOrIndicator | Sparse, *, sample_weight: onp.ToFloat1D | None = None
) -> float: ...

###
# NOTE: `y_pred` was renamed to `y_proba` in scikit-learn 1.9, and will be removed in 1.11. Until then, `y_proba` has a
# default at runtime, but one of the two is required. Hence the overloads of `log_loss` and of `d2_log_loss_score`.

@overload
def log_loss(
    y_true: ToLabel1DOrIndicator,
    y_proba: ToFloat1D2D,
    *,
    normalize: Bool = True,
    sample_weight: onp.ToFloat1D | None = None,
    labels: ToLabel1D | None = None,
    y_pred: Literal["deprecated"] = "deprecated",
) -> float: ...
@overload
@deprecated("`y_pred` was renamed to `y_proba` in version 1.9 and will be removed in 1.11. Use `y_proba` instead.")
def log_loss(
    y_true: ToLabel1DOrIndicator,
    y_proba: None = None,
    *,
    normalize: Bool = True,
    sample_weight: onp.ToFloat1D | None = None,
    labels: ToLabel1D | None = None,
    y_pred: ToFloat1D2D,
) -> float: ...

# NOTE: This is called with the validated targets, which are arrays.
def _log_loss(
    transformed_labels: onp.Array2D[_Number],
    y_proba: onp.Array2D[npc.floating],
    *,
    normalize: Bool = True,
    sample_weight: onp.ToFloat1D | None = None,
) -> float: ...

#
def hinge_loss(
    y_true: ToLabel1D, pred_decision: ToFloat1D2D, *, labels: ToLabel1D | None = None, sample_weight: onp.ToFloat1D | None = None
) -> float: ...

# NOTE: This is called with the validated targets, which are an array.
def _one_hot_encoding_binary_target(
    y_true: onp.Array1D[_Number | np.str_ | np.object_], pos_label: Label, target_xp: ModuleType, target_device: Any
) -> onp.Array2D[np.int64]: ...

# NOTE: The `y_prob` is returned with two columns, and with the dtype that it came with: an integer stays an integer.
def _validate_binary_probabilistic_prediction(
    y_true: ToLabel1D, y_prob: onp.ToFloat1D, sample_weight: onp.ToFloat1D | None, pos_label: Label | None
) -> tuple[onp.Array2D[np.int64], onp.Array2D[npc.floating | npc.integer]]: ...

#
def brier_score_loss(
    y_true: ToLabel1D,
    y_proba: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    pos_label: Label | None = None,
    labels: ToLabel1D | None = None,
    scale_by_half: Bool | Literal["auto"] = "auto",
) -> float: ...

# NOTE: With fewer than two samples these two warn and return `float("nan")`. The first one is documented to return a
# `float or ndarray of floats`, but it always returns a `float`.
@overload
def d2_log_loss_score(
    y_true: ToLabel1DOrIndicator,
    y_proba: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    labels: ToLabel1D | None = None,
    y_pred: Literal["deprecated"] = "deprecated",
) -> float: ...
@overload
@deprecated("`y_pred` was renamed to `y_proba` in version 1.9 and will be removed in 1.11. Use `y_proba` instead.")
def d2_log_loss_score(
    y_true: ToLabel1DOrIndicator,
    y_proba: None = None,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    labels: ToLabel1D | None = None,
    y_pred: ToFloat1D2D,
) -> float: ...

#
def d2_brier_score(
    y_true: ToLabel1D,
    y_proba: ToFloat1D2D,
    *,
    sample_weight: onp.ToFloat1D | None = None,
    pos_label: Label | None = None,
    labels: ToLabel1D | None = None,
) -> float: ...
