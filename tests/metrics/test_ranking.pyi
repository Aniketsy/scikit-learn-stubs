from collections.abc import Callable
from typing import Any, Literal, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix_at_thresholds,
    coverage_error,
    dcg_score,
    det_curve,
    f1_score,
    label_ranking_average_precision_score,
    label_ranking_loss,
    metric_at_thresholds,
    ndcg_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
)
from sklearn.metrics._ranking import (
    _binary_roc_auc_score,
    _check_dcg_target_type,
    _dcg_sample_scores,
    _multiclass_roc_auc_score,
    _ndcg_sample_scores,
    _sort_inputs_and_compute_classification_thresholds,
    _tie_averaged_dcg,
)

type _Number = npc.floating | npc.integer | np.bool
type _Float1D = onp.Array1D[np.float64]
type _Thresholds = onp.Array1D[_Number]
type _Counts = onp.Array1D[npc.floating]

# the labels of the samples, which are of two classes, and the score of the positive class
y_true: onp.Array1D[np.int64]
y_score: onp.Array1D[np.float64]
# the same labels as strings
y_true_str: onp.Array1D[np.str_]
# multiclass targets: the labels of three classes, as numbers and as strings, and the probability of each class
y_multi: onp.Array1D[np.int64]
y_multi_str: onp.Array1D[np.str_]
Y_proba: onp.Array2D[np.float64]
# multilabel targets: the label indicator matrix of three labels, and the score of each label
Y_true: onp.Array2D[np.int64]
Y_score: onp.Array2D[np.float64]
Y_true_list: list[list[int]]
Y_score_list: list[list[float]]
Y_true_sparse: sp.csr_matrix[np.int64]
Y_score_sparse: sp.csr_array[np.float64]

sample_weight: onp.Array1D[np.float64]

###
# The area under a curve is a number.

x: onp.Array1D[np.float64]
y: onp.Array1D[np.float64]

assert_type(auc(x, y), float)
assert_type(auc(x=[0.0, 0.5, 1.0], y=[0.0, 0.8, 1.0]), float)
assert_type(auc([0, 1, 2], (0.5, 1.0, 1.5)), float)
assert_type(auc(range(3), [0.0, 1.0, 1.0]), float)
assert_type(auc(x.astype(np.float32), y.astype(np.float32)), float)

auc(x)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
auc(x, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
auc(1.0, 2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
auc(["a", "b"], [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
auc(Y_score_list, y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
auc(Y_score_sparse, y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
auc(x, Y_score_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
auc(x, Y_score_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# A curve is returned as arrays: two coordinates for each threshold, and the thresholds.

# the false positive rate and the true positive rate
assert_type(roc_curve(y_true, y_score), tuple[_Float1D, _Float1D, _Float1D])
# the false positive rate and the false negative rate
assert_type(det_curve(y_true, y_score), tuple[_Float1D, _Float1D, _Float1D])
# the precision and the recall
assert_type(precision_recall_curve(y_true, y_score), tuple[_Float1D, _Float1D, _Thresholds])
# and the counts of the true negatives, the false positives, the false negatives and the true positives
assert_type(confusion_matrix_at_thresholds(y_true, y_score), tuple[_Counts, _Counts, _Counts, _Counts, _Thresholds])

assert_type(
    roc_curve(y_true=y_true, y_score=y_score, pos_label=1, sample_weight=sample_weight, drop_intermediate=False),
    tuple[_Float1D, _Float1D, _Float1D],
)
assert_type(
    det_curve(y_true=y_true, y_score=y_score, pos_label=1, sample_weight=sample_weight, drop_intermediate=True),
    tuple[_Float1D, _Float1D, _Float1D],
)
assert_type(
    precision_recall_curve(y_true=y_true, y_score=y_score, pos_label=1, sample_weight=sample_weight, drop_intermediate=True),
    tuple[_Float1D, _Float1D, _Thresholds],
)
assert_type(
    confusion_matrix_at_thresholds(y_true=y_true, y_score=y_score, pos_label=1, sample_weight=sample_weight),
    tuple[_Counts, _Counts, _Counts, _Counts, _Thresholds],
)

# the labels are numbers, booleans or strings
assert_type(roc_curve([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.35]), tuple[_Float1D, _Float1D, _Float1D])
assert_type(roc_curve((0, 1, 1, 0), (0.1, 0.9, 0.4, 0.35)), tuple[_Float1D, _Float1D, _Float1D])
assert_type(roc_curve([False, True, True, False], [0.1, 0.9, 0.4, 0.35]), tuple[_Float1D, _Float1D, _Float1D])
assert_type(roc_curve(y_true > 0, y_score), tuple[_Float1D, _Float1D, _Float1D])
assert_type(precision_recall_curve([-1, 1, 1, -1], [0.1, 0.9, 0.4, 0.35]), tuple[_Float1D, _Float1D, _Thresholds])
# of two strings, one has to be named as the positive class
assert_type(roc_curve(y_true_str, y_score, pos_label="b"), tuple[_Float1D, _Float1D, _Float1D])
assert_type(
    roc_curve(["spam", "ham", "spam", "ham"], [0.9, 0.2, 0.6, 0.7], pos_label="spam"), tuple[_Float1D, _Float1D, _Float1D]
)
assert_type(precision_recall_curve(y_true_str, y_score, pos_label="b"), tuple[_Float1D, _Float1D, _Thresholds])
assert_type(
    confusion_matrix_at_thresholds(y_true_str, y_score, pos_label="b"), tuple[_Counts, _Counts, _Counts, _Counts, _Thresholds]
)
assert_type(roc_curve(y_true, y_score, pos_label=None), tuple[_Float1D, _Float1D, _Float1D])
assert_type(roc_curve(y_true, y_score, pos_label=np.int64(1)), tuple[_Float1D, _Float1D, _Float1D])
assert_type(roc_curve(y_true > 0, y_score, pos_label=True), tuple[_Float1D, _Float1D, _Float1D])
assert_type(roc_curve(y_true.astype(np.float64), y_score, pos_label=1.0), tuple[_Float1D, _Float1D, _Float1D])
# `det_curve` also takes its parameters by position
assert_type(det_curve(y_true_str, y_score, "b"), tuple[_Float1D, _Float1D, _Float1D])
assert_type(det_curve(y_true, y_score, None, sample_weight, np.True_), tuple[_Float1D, _Float1D, _Float1D])

# the scores are numbers of any dtype, and so are the thresholds, unless the function converts them to `float64`
assert_type(roc_curve(y_true, y_score.astype(np.float32)), tuple[_Float1D, _Float1D, _Float1D])
assert_type(roc_curve(y_true, [1, 9, 4, 3, 8, 6]), tuple[_Float1D, _Float1D, _Float1D])
assert_type(det_curve(y_true, y_score.astype(np.float32)), tuple[_Float1D, _Float1D, _Float1D])
assert_type(precision_recall_curve(y_true, y_score.astype(np.float32)), tuple[_Float1D, _Float1D, _Thresholds])
assert_type(precision_recall_curve(y_true, [1, 9, 4, 3, 8, 6]), tuple[_Float1D, _Float1D, _Thresholds])
assert_type(precision_recall_curve(y_true, y_score > 0.5), tuple[_Float1D, _Float1D, _Thresholds])
assert_type(precision_recall_curve(y_true, y_score)[2], _Thresholds)
# the counts are of the dtype of the scores here, which is `float32`
assert_type(
    confusion_matrix_at_thresholds(y_true, y_score.astype(np.float32)), tuple[_Counts, _Counts, _Counts, _Counts, _Thresholds]
)
assert_type(confusion_matrix_at_thresholds(y_true, [1, 9, 4, 3, 8, 6])[0], _Counts)

# the weights of the samples are numbers with one dimension
assert_type(roc_curve(y_true, y_score, sample_weight=[1, 2, 1, 1, 2, 1]), tuple[_Float1D, _Float1D, _Float1D])
assert_type(roc_curve(y_true, y_score, sample_weight=sample_weight >= 1), tuple[_Float1D, _Float1D, _Float1D])
assert_type(roc_curve(y_true, y_score, sample_weight=None, drop_intermediate=np.False_), tuple[_Float1D, _Float1D, _Float1D])
assert_type(precision_recall_curve(y_true, y_score, drop_intermediate=np.True_), tuple[_Float1D, _Float1D, _Thresholds])
assert_type(precision_recall_curve(y_true, y_score, sample_weight=None), tuple[_Float1D, _Float1D, _Thresholds])
assert_type(
    confusion_matrix_at_thresholds(y_true, y_score, pos_label=None), tuple[_Counts, _Counts, _Counts, _Counts, _Thresholds]
)

roc_curve(y_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
roc_curve(y_true, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
roc_curve(y_true, ["a", "b"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the labels and the scores have one dimension, and cannot be sparse
roc_curve(Y_true_list, y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
roc_curve(Y_true_sparse, y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
roc_curve(y_true, Y_score_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
roc_curve(y_true, Y_score_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
det_curve(Y_true_list, y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
det_curve(Y_true_sparse, y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
det_curve(y_true, Y_score_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
det_curve(y_true, Y_score_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
precision_recall_curve(Y_true_list, y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
precision_recall_curve(Y_true_sparse, y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
precision_recall_curve(y_true, Y_score_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
precision_recall_curve(y_true, Y_score_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
confusion_matrix_at_thresholds(Y_true_list, y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
confusion_matrix_at_thresholds(Y_true_sparse, y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
confusion_matrix_at_thresholds(y_true, Y_score_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
confusion_matrix_at_thresholds(y_true, Y_score_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
roc_curve(y_true, y_score, pos_label=[1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
roc_curve(y_true, y_score, drop_intermediate=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
roc_curve(y_true, y_score, sample_weight=1.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
roc_curve(y_true, y_score, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
det_curve(y_true, y_score, drop_intermediate=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
det_curve(y_true, y_score, drop_intermediate=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
precision_recall_curve(y_true, y_score, drop_intermediate=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
roc_curve(y_true, y_score, drop_intermediate=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
precision_recall_curve(y_true, y_score, pos_label=(0, 1))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the weights of the samples have one dimension
det_curve(y_true, y_score, sample_weight=Y_score_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
confusion_matrix_at_thresholds(y_true, y_score, sample_weight=Y_score_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# not every function has every parameter
roc_curve(y_true, y_score, average="macro")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
confusion_matrix_at_thresholds(y_true, y_score, drop_intermediate=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# and apart from the targets, the parameters are passed by keyword, except those of `det_curve`
roc_curve(y_true, y_score, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
precision_recall_curve(y_true, y_score, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
det_curve(y_true, y_score, 1, sample_weight, False, None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
# NOTE: This one works at runtime until scikit-learn 1.11, with a `FutureWarning`.
confusion_matrix_at_thresholds(y_true, y_score, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# The average precision and the area under the ROC curve are numbers.

assert_type(average_precision_score(y_true, y_score), float)
assert_type(roc_auc_score(y_true, y_score), float)
assert_type(
    average_precision_score(y_true=y_true, y_score=y_score, average="macro", pos_label=1, sample_weight=sample_weight), float
)
assert_type(
    roc_auc_score(
        y_true=y_true,
        y_score=y_score,
        average="macro",
        sample_weight=sample_weight,
        max_fpr=None,
        multi_class="raise",
        labels=None,
    ),
    float,
)
assert_type(average_precision_score([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.35]), float)
assert_type(roc_auc_score([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.35]), float)
assert_type(roc_auc_score([False, True, True, False], [0.1, 0.9, 0.4, 0.35]), float)
assert_type(roc_auc_score(y_true_str, y_score), float)
assert_type(roc_auc_score(y_true, y_score.astype(np.float32), sample_weight=[1, 2, 1, 1, 2, 1]), float)
assert_type(average_precision_score(y_true, [1, 9, 4, 3, 8, 6]), float)
assert_type(average_precision_score(y_true, y_score, sample_weight=None), float)
# the positive class is one of the labels
assert_type(average_precision_score(y_true_str, y_score, pos_label="b"), float)
assert_type(average_precision_score(y_true > 0, y_score, pos_label=True), float)
assert_type(average_precision_score(y_true, y_score, pos_label=np.int64(0)), float)
# the area under a part of the ROC curve
assert_type(roc_auc_score(y_true, y_score, max_fpr=0.5), float)
assert_type(roc_auc_score(y_true, y_score, max_fpr=1), float)
assert_type(roc_auc_score(y_true, y_score, max_fpr=np.float64(0.5)), float)

# multiclass targets take the scores of each class,
assert_type(average_precision_score(y_multi, Y_proba), float)
assert_type(average_precision_score(y_multi_str, Y_proba, average="weighted"), float)
assert_type(roc_auc_score(y_multi, Y_proba, multi_class="ovr"), float)
assert_type(roc_auc_score(y_multi, Y_proba, multi_class="ovr", average="micro", sample_weight=sample_weight), float)
assert_type(roc_auc_score(y_multi, Y_proba, multi_class="ovo", average="weighted", labels=[0, 1, 2]), float)
assert_type(roc_auc_score(y_multi_str, Y_proba, multi_class="ovo", labels=("a", "b", "c")), float)
assert_type(roc_auc_score([0, 1, 2], [[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]], multi_class="ovr"), float)
# and multilabel targets a label indicator matrix with the scores of each label
assert_type(average_precision_score(Y_true, Y_score), float)
assert_type(roc_auc_score(Y_true, Y_score), float)
assert_type(average_precision_score(Y_true, Y_score, average="micro"), float)
assert_type(average_precision_score(Y_true, Y_score, average="samples", sample_weight=sample_weight), float)
assert_type(roc_auc_score(Y_true, Y_score, average="weighted", sample_weight=sample_weight, max_fpr=0.5), float)
assert_type(roc_auc_score(Y_true > 0, Y_score.astype(np.float32), average="samples"), float)
assert_type(average_precision_score(Y_true_list, Y_score_list), float)
assert_type(roc_auc_score([[1, 0], [0, 1], [1, 1], [0, 0]], [[0.9, 0.1], [0.2, 0.8], [0.6, 0.7], [0.3, 0.2]]), float)

# with `average=None`, the result is the score of each class or of each label, but one number for binary targets
assert_type(average_precision_score(Y_true, Y_score, average=None), float | _Float1D)
assert_type(roc_auc_score(Y_true, Y_score, average=None), float | _Float1D)
assert_type(average_precision_score(y_multi, Y_proba, average=None), float | _Float1D)
assert_type(roc_auc_score(y_multi, Y_proba, average=None, multi_class="ovr"), float | _Float1D)
assert_type(average_precision_score(y_true, y_score, average=None, pos_label=1), float | _Float1D)
assert_type(roc_auc_score(y_true, y_score, average=None, sample_weight=sample_weight, max_fpr=0.5), float | _Float1D)
assert_type(average_precision_score(Y_true_list, Y_score_list, average=None), float | _Float1D)
assert_type(roc_auc_score(Y_true_list, Y_score_list, average=None), float | _Float1D)

# an average that is not known gives either
average: Literal["micro", "macro", "samples", "weighted"] | None
assert_type(average_precision_score(Y_true, Y_score, average=average), float | _Float1D)
assert_type(roc_auc_score(Y_true, Y_score, average=average), float | _Float1D)

average_precision_score(y_true)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
roc_auc_score(y_true)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
average_precision_score(y_true, y_score, average="binary")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
roc_auc_score(y_true, y_score, average="binary")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
average_precision_score(y_true, y_score, pos_label=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
average_precision_score(y_true, y_score, average=None, pos_label=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
roc_auc_score(y_true, y_score, multi_class="other")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
roc_auc_score(y_true, y_score, max_fpr="0.5")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
roc_auc_score(y_true, y_score, labels=1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
average_precision_score(y_true, ["a", "b"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the label indicator matrix cannot be sparse, and the scores cannot be either
average_precision_score(Y_true_sparse, Y_score)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
roc_auc_score(Y_true_sparse, Y_score)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
average_precision_score(Y_true, Y_score_sparse)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
roc_auc_score(Y_true, Y_score_sparse)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
average_precision_score(Y_true_sparse, Y_score, average=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
roc_auc_score(Y_true_sparse, Y_score, average=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the weights of the samples have one dimension, and so have the labels of the classes
average_precision_score(y_true, y_score, sample_weight=Y_score_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
roc_auc_score(y_true, y_score, sample_weight=Y_score_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
roc_auc_score(y_multi, Y_proba, multi_class="ovr", labels=[[0, 1, 2]])  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the average is passed by keyword, like the other parameters
average_precision_score(y_true, y_score, "macro")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
roc_auc_score(y_true, y_score, "macro")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# and not every function has every parameter
roc_auc_score(y_true, y_score, pos_label=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
average_precision_score(y_multi, Y_proba, multi_class="ovr")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

# NOTE: This one works at runtime, but the result is then an `np.float32`, which is not a `float`.
roc_auc_score(y_true, y_score, max_fpr=np.float32(0.5))  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
roc_auc_score(y_true, y_score, average=None, max_fpr=np.float32(0.5))  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The ranking metrics of multilabel targets are numbers.

assert_type(label_ranking_average_precision_score(Y_true, Y_score), float)
assert_type(coverage_error(Y_true, Y_score), float)
assert_type(label_ranking_loss(Y_true, Y_score), float)
assert_type(label_ranking_average_precision_score(y_true=Y_true, y_score=Y_score, sample_weight=sample_weight), float)
assert_type(coverage_error(y_true=Y_true, y_score=Y_score, sample_weight=sample_weight), float)
assert_type(label_ranking_loss(y_true=Y_true, y_score=Y_score, sample_weight=sample_weight), float)
assert_type(label_ranking_average_precision_score([[1, 0, 0], [0, 0, 1]], [[0.75, 0.5, 1], [1, 0.2, 0.1]]), float)
assert_type(coverage_error([[1, 0, 0], [0, 0, 1]], [[0.75, 0.5, 1], [1, 0.2, 0.1]]), float)
assert_type(label_ranking_loss([[True, False, False], [False, False, True]], [[3, 2, 1], [1, 2, 3]]), float)
assert_type(coverage_error(Y_true > 0, Y_score.astype(np.float32), sample_weight=[1, 2, 1, 1, 2, 1]), float)
assert_type(label_ranking_loss(Y_true_list, Y_score_list, sample_weight=None), float)
# two of them also take the label indicator matrix as a sparse matrix
assert_type(label_ranking_average_precision_score(Y_true_sparse, Y_score), float)
assert_type(label_ranking_loss(Y_true_sparse, Y_score), float)
assert_type(label_ranking_average_precision_score(sp.csc_array(Y_true), Y_score, sample_weight=sample_weight), float)
assert_type(label_ranking_loss(Y_true_sparse.tocoo(), Y_score_list), float)

coverage_error(Y_true_sparse, Y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the scores cannot be sparse
label_ranking_average_precision_score(Y_true, Y_score_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
coverage_error(Y_true, Y_score_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
label_ranking_loss(Y_true, Y_score_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# and the targets have two dimensions
label_ranking_average_precision_score([0, 1, 1], [0.1, 0.9, 0.4])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
coverage_error([0, 1, 1], [0.1, 0.9, 0.4])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
label_ranking_loss([0, 1, 1], [0.1, 0.9, 0.4])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
label_ranking_average_precision_score([0, 1, 1], Y_score)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
label_ranking_average_precision_score(Y_true, [0.1, 0.9, 0.4])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
coverage_error([0, 1, 1], Y_score)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
coverage_error(Y_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
label_ranking_loss(Y_true, Y_score, sample_weight)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
label_ranking_average_precision_score(Y_true, Y_score, sample_weight)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
label_ranking_loss(Y_true, Y_score, sample_weight=1.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
coverage_error(Y_true, Y_score, sample_weight=Y_score_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
coverage_error(Y_true, Y_score, average="macro")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# The discounted cumulative gain takes the true score of each label, and the predicted score of each label.

Y_relevance: onp.Array2D[np.float64]

assert_type(dcg_score(Y_relevance, Y_score), float)
assert_type(ndcg_score(Y_relevance, Y_score), float)
assert_type(
    dcg_score(y_true=Y_relevance, y_score=Y_score, k=2, log_base=2, sample_weight=sample_weight, ignore_ties=False), float
)
assert_type(ndcg_score(y_true=Y_relevance, y_score=Y_score, k=2, sample_weight=sample_weight, ignore_ties=False), float)
assert_type(dcg_score([[10, 0, 0, 1, 5]], [[0.1, 0.2, 0.3, 4, 70]]), float)
assert_type(ndcg_score([[10, 0, 0, 1, 5]], [[0.1, 0.2, 0.3, 4, 70]]), float)
# a label indicator matrix holds true scores as well
assert_type(dcg_score(Y_true, Y_score), float)
assert_type(ndcg_score(Y_true > 0, Y_score.astype(np.float32)), float)
assert_type(dcg_score(Y_true_list, Y_score_list, sample_weight=[1, 2, 1, 1, 2, 1]), float)
assert_type(dcg_score(Y_relevance, Y_score, k=np.int64(2), log_base=np.float32(2.5), ignore_ties=np.True_), float)
assert_type(dcg_score(Y_relevance, Y_score, k=None, log_base=10), float)
assert_type(ndcg_score(Y_relevance, Y_score, k=np.int64(1), ignore_ties=True), float)
assert_type(ndcg_score(Y_relevance, Y_score, k=None, sample_weight=None), float)

dcg_score(Y_relevance)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
dcg_score(Y_relevance, Y_score, 2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
dcg_score(Y_relevance, Y_score, k=2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ndcg_score(Y_relevance, Y_score, k=2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
dcg_score(Y_relevance, Y_score, log_base="2")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
dcg_score(Y_relevance, Y_score, log_base=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
dcg_score(Y_relevance, Y_score, ignore_ties=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ndcg_score(Y_relevance, Y_score, ignore_ties=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ndcg_score(Y_relevance, Y_score, sample_weight=2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the base of the logarithm can only be set for the gain that is not normalized
ndcg_score(Y_relevance, Y_score, log_base=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
dcg_score(Y_true_sparse, Y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ndcg_score(Y_relevance, Y_score_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
dcg_score(Y_relevance, Y_score_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ndcg_score(Y_true_sparse, Y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
dcg_score([1, 0, 2], [0.5, 0.2, 0.1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
dcg_score(Y_relevance, [0.5, 0.2, 0.1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ndcg_score([1, 0, 2], Y_score)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The top-k accuracy takes the labels, and the scores of each class.

assert_type(top_k_accuracy_score(y_multi, Y_proba), float)
assert_type(
    top_k_accuracy_score(y_true=y_multi, y_score=Y_proba, k=1, normalize=True, sample_weight=sample_weight, labels=[0, 1, 2]),
    float,
)
assert_type(top_k_accuracy_score([0, 1, 2, 2], [[0.5, 0.2, 0.2], [0.3, 0.4, 0.2], [0.2, 0.4, 0.3], [0.7, 0.2, 0.1]]), float)
assert_type(top_k_accuracy_score(y_multi, Y_proba, k=np.int64(1), normalize=np.False_), float)
assert_type(top_k_accuracy_score(y_multi, Y_proba, normalize=False, sample_weight=[1, 2, 1, 1, 2, 1]), float)
assert_type(top_k_accuracy_score(y_multi_str, Y_proba, labels=["a", "b", "c"]), float)
assert_type(top_k_accuracy_score(y_multi, Y_proba.astype(np.float32), labels=(0, 1, 2)), float)
# binary targets take the score of the positive class
assert_type(top_k_accuracy_score(y_true, y_score, k=1), float)
assert_type(top_k_accuracy_score(y_true > 0, y_score, k=1, labels=None), float)

top_k_accuracy_score(y_multi)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
top_k_accuracy_score(y_multi, Y_proba, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
top_k_accuracy_score(y_multi, Y_proba, k=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
top_k_accuracy_score(y_multi, Y_proba, k=1.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
top_k_accuracy_score(y_multi, Y_proba, normalize=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
top_k_accuracy_score(y_multi, Y_proba, labels=3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
top_k_accuracy_score(y_multi, Y_proba, labels=[[0, 1, 2]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
top_k_accuracy_score(y_multi, Y_proba, average="macro")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# the labels have one dimension: multilabel targets are not supported
top_k_accuracy_score(Y_true_list, Y_proba)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
top_k_accuracy_score(Y_true_sparse, Y_proba)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
top_k_accuracy_score(y_multi, Y_score_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# A metric at each threshold: the values of the metric, and the thresholds.

# a metric of the caller, which takes the true labels and the predicted labels
metric_func: Callable[..., float]

assert_type(metric_at_thresholds(y_true, y_score, accuracy_score), tuple[onp.ArrayND[Any], _Thresholds])
assert_type(
    metric_at_thresholds(
        y_true=y_true,
        y_score=y_score,
        metric_func=accuracy_score,
        sample_weight=sample_weight,
        metric_params={"normalize": False},
    ),
    tuple[onp.ArrayND[Any], _Thresholds],
)
assert_type(
    metric_at_thresholds(y_true, y_score, f1_score, metric_params={"zero_division": 0}), tuple[onp.ArrayND[Any], _Thresholds]
)
assert_type(metric_at_thresholds(y_true_str, y_score, metric_func), tuple[onp.ArrayND[Any], _Thresholds])
assert_type(
    metric_at_thresholds([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.35], accuracy_score, sample_weight=[1, 2, 1, 1], metric_params=None),
    tuple[onp.ArrayND[Any], _Thresholds],
)
# the values have one dimension if the metric is a number, and two if it is e.g. a tuple of numbers
assert_type(
    metric_at_thresholds(
        y_true, y_score, precision_recall_fscore_support, metric_params={"average": "binary", "zero_division": 0}
    ),
    tuple[onp.ArrayND[Any], _Thresholds],
)
assert_type(metric_at_thresholds(y_true, y_score, accuracy_score)[0].shape, tuple[Any, ...])
assert_type(metric_at_thresholds(y_true, y_score.astype(np.float32), accuracy_score)[1], _Thresholds)

metric_at_thresholds(y_true, y_score)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
metric_at_thresholds(y_true, y_score, "accuracy")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric_at_thresholds(y_true, y_score, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the labels and the scores have one dimension, and cannot be sparse
metric_at_thresholds(Y_true_list, y_score, metric_func)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric_at_thresholds(Y_true_sparse, y_score, metric_func)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric_at_thresholds(y_true, Y_score_list, metric_func)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric_at_thresholds(y_true, Y_score_sparse, metric_func)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric_at_thresholds(y_true, y_score, accuracy_score, sample_weight)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
metric_at_thresholds(y_true, y_score, accuracy_score, pos_label=1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# the parameters of the metric are a `dict`
metric_at_thresholds(y_true, y_score, accuracy_score, metric_params=[("normalize", False)])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# with the names of the parameters as keys
metric_at_thresholds(y_true, y_score, accuracy_score, metric_params={1: False})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]

###
# The private functions of the area under the ROC curve

assert_type(_binary_roc_auc_score(y_true, y_score), float)
assert_type(_binary_roc_auc_score([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.35], [1, 2, 1, 1], 0.5), float)
assert_type(_binary_roc_auc_score(y_true > 0, y_score, sample_weight=sample_weight, max_fpr=None), float)
# NOTE: the labels cannot be strings here, and `max_fpr` cannot be an `np.float32`, which would be returned as one
_binary_roc_auc_score(y_true_str, y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_binary_roc_auc_score(y_true, y_score, None, np.float32(0.5))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_binary_roc_auc_score(y_true, Y_score_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the result is a number, or an array without dimensions for `multi_class="ovo"`, or with `average=None` the score of each class
assert_type(_multiclass_roc_auc_score(y_multi, Y_proba, None, "ovr", "macro", None), float | onp.Array0D[np.float64] | _Float1D)
assert_type(
    _multiclass_roc_auc_score(y_multi, Y_proba, [0, 1, 2], "ovo", "weighted", None), float | onp.Array0D[np.float64] | _Float1D
)
assert_type(
    _multiclass_roc_auc_score(y_multi_str, Y_proba, None, "ovr", None, sample_weight), float | onp.Array0D[np.float64] | _Float1D
)
assert_type(
    _multiclass_roc_auc_score(
        y_true=y_multi, y_score=Y_proba, labels=(0, 1, 2), multi_class="ovr", average="micro", sample_weight=sample_weight
    ),
    float | onp.Array0D[np.float64] | _Float1D,
)
_multiclass_roc_auc_score(y_multi, Y_proba)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_multiclass_roc_auc_score(y_multi, Y_proba, None, "raise", "macro", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_multiclass_roc_auc_score(y_multi, Y_proba, None, "ovr", "samples", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# NOTE: this one needs arrays, and the scores of each class
_multiclass_roc_auc_score([0, 1, 2, 2, 1, 0], Y_proba, None, "ovr", "macro", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_multiclass_roc_auc_score(y_multi, Y_score_list, None, "ovr", "macro", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_multiclass_roc_auc_score(y_multi, y_score, None, "ovr", "macro", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_multiclass_roc_auc_score(y_multi, Y_proba, None, "ovr", "weighted", [1, 2, 1, 1, 2, 1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The private function of the thresholds returns the sorted labels, scores and weights, and the indices of the thresholds.

assert_type(
    _sort_inputs_and_compute_classification_thresholds(y_true, y_score),
    tuple[
        onp.Array1D[_Number | np.str_ | np.object_],
        onp.Array1D[_Number],
        onp.Array1D[np.float32 | np.float64] | None,
        onp.Array1D[np.intp],
    ],
)
assert_type(
    _sort_inputs_and_compute_classification_thresholds(["a", "b", "b"], [1, 3, 2], [1.0, 2.0, 0.5])[0],
    onp.Array1D[_Number | np.str_ | np.object_],
)
assert_type(
    _sort_inputs_and_compute_classification_thresholds(y_true_str, y_score > 0.5, sample_weight=sample_weight)[1],
    onp.Array1D[_Number],
)
assert_type(
    _sort_inputs_and_compute_classification_thresholds(y_true, y_score, sample_weight.astype(np.float32))[2],
    onp.Array1D[np.float32 | np.float64] | None,
)
assert_type(_sort_inputs_and_compute_classification_thresholds(y_true, y_score, None)[3], onp.Array1D[np.intp])
_sort_inputs_and_compute_classification_thresholds(y_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_sort_inputs_and_compute_classification_thresholds(y_true, Y_score_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The private functions of the discounted cumulative gain return the gain of each sample.

# the true scores and the predicted scores of the labels of one sample, and the sums of the discounts
y_relevance: onp.Array1D[np.int64]
discount_cumsum: onp.Array1D[np.float64]

assert_type(_dcg_sample_scores(Y_relevance, Y_score), _Float1D)
assert_type(_dcg_sample_scores(Y_true, Y_score, 2, 2.5, True), _Float1D)
assert_type(
    _dcg_sample_scores(Y_true > 0, Y_score.astype(np.float32), k=np.int64(2), log_base=3, ignore_ties=np.False_), _Float1D
)
assert_type(_ndcg_sample_scores(Y_relevance, Y_score), _Float1D)
assert_type(_ndcg_sample_scores(Y_true, Y_score, 2, True), _Float1D)
assert_type(_ndcg_sample_scores(Y_relevance, Y_score, k=None, ignore_ties=np.False_), _Float1D)
assert_type(_tie_averaged_dcg(y_relevance, y_score, discount_cumsum), np.float64)
assert_type(_tie_averaged_dcg(y_true > 0, y_score.astype(np.float32), discount_cumsum.astype(np.float32)), np.float64)
# NOTE: these need arrays, and booleans cannot be the predicted scores
_dcg_sample_scores(Y_true_list, Y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_dcg_sample_scores(Y_true, Y_score > 0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_dcg_sample_scores(y_relevance, y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_dcg_sample_scores(Y_relevance, Y_score, 2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_dcg_sample_scores(Y_relevance, Y_score, log_base=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ndcg_sample_scores(Y_true, Y_score_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ndcg_sample_scores(Y_true_list, Y_score)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ndcg_sample_scores(Y_true, Y_score > 0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ndcg_sample_scores(Y_relevance, Y_score, 2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_ndcg_sample_scores(Y_true, Y_score, log_base=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
_tie_averaged_dcg(y_relevance, [0.5, 0.2, 0.9, 0.1, 0.3, 0.7], discount_cumsum)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_tie_averaged_dcg(y_relevance, y_score, [1.0, 1.6, 2.1, 2.5, 2.9, 3.3])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_tie_averaged_dcg(y_relevance, y_score)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

assert_type(_check_dcg_target_type(Y_relevance), None)
assert_type(_check_dcg_target_type([[1, 0, 2], [0, 1, 1]]), None)
assert_type(_check_dcg_target_type(Y_true_sparse), None)
_check_dcg_target_type([1, 0, 2])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
