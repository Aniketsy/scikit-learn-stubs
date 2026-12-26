from types import ModuleType
from typing import Any, Literal, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Label, ToLabel1D
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    class_likelihood_ratios,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    d2_brier_score,
    d2_log_loss_score,
    f1_score,
    fbeta_score,
    hamming_loss,
    hinge_loss,
    jaccard_score,
    log_loss,
    matthews_corrcoef,
    multilabel_confusion_matrix,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    zero_one_loss,
)
from sklearn.metrics._classification import (
    _check_set_wise_labels,
    _check_targets,
    _check_zero_division,
    _log_loss,
    _one_hot_encoding_binary_target,
    _one_hot_encoding_multiclass_target,
    _prf_divide,
    _validate_binary_probabilistic_prediction,
    _validate_multiclass_probabilistic_prediction,
    _warn_prf,
)

type _Number = npc.floating | npc.integer | np.bool
type _Scores = onp.Array1D[np.float64]

# the labels of the samples, which are of two classes
y_true: onp.Array1D[np.int64]
y_pred: onp.Array1D[np.int64]
# the same labels as strings
y_true_str: onp.Array1D[np.str_]
y_pred_str: onp.Array1D[np.str_]
# multilabel targets: the label indicator matrices of three labels
Y_true: onp.Array2D[np.int64]
Y_pred: onp.Array2D[np.int64]
Y_true_sparse: sp.csr_matrix[np.int64]
Y_pred_sparse: sp.csr_array[np.int64]
# the probability of the positive class, the probabilities of both classes, and the decision values
y_proba: onp.Array1D[np.float64]
Y_proba: onp.Array2D[np.float64]
y_decision: onp.Array1D[np.float64]

sample_weight: onp.Array1D[np.float64]

###
# The result is a number.

assert_type(accuracy_score(y_true, y_pred), float)
assert_type(balanced_accuracy_score(y_true, y_pred), float)
assert_type(cohen_kappa_score(y_true, y_pred), float)
assert_type(f1_score(y_true, y_pred), float)
assert_type(fbeta_score(y_true, y_pred, beta=0.5), float)
assert_type(hamming_loss(y_true, y_pred), float)
assert_type(jaccard_score(y_true, y_pred), float)
assert_type(matthews_corrcoef(y_true, y_pred), float)
assert_type(precision_score(y_true, y_pred), float)
assert_type(recall_score(y_true, y_pred), float)
assert_type(zero_one_loss(y_true, y_pred), float)
# these compare the labels with probabilities, or with decision values
assert_type(brier_score_loss(y_true, y_proba), float)
assert_type(d2_brier_score(y_true, y_proba), float)
assert_type(d2_log_loss_score(y_true, y_proba), float)
assert_type(hinge_loss(y_true, y_decision), float)
assert_type(log_loss(y_true, y_proba), float)
# and this one returns two numbers: the positive and the negative likelihood ratio
assert_type(class_likelihood_ratios(y_true, y_pred), tuple[float, float])

assert_type(accuracy_score(y_true=[0, 1, 1, 0], y_pred=[0, 1, 0, 0]), float)
assert_type(accuracy_score(y_true, y_pred, normalize=False, sample_weight=sample_weight), float)
assert_type(zero_one_loss(y_true, y_pred, normalize=False, sample_weight=sample_weight), float)
assert_type(hamming_loss(y_true, y_pred, sample_weight=sample_weight), float)
assert_type(matthews_corrcoef(y_true, y_pred, sample_weight=sample_weight), float)
assert_type(balanced_accuracy_score(y_true, y_pred, sample_weight=sample_weight, adjusted=True), float)
assert_type(cohen_kappa_score(y_true, y_pred, labels=[0, 1], weights="linear", sample_weight=sample_weight), float)
assert_type(class_likelihood_ratios(y_true, y_pred, labels=[0, 1], sample_weight=sample_weight), tuple[float, float])

###
# The labels are array-likes of numbers, of booleans, or of strings.

assert_type(accuracy_score([0, 1, 1, 0], [0, 1, 0, 0]), float)
assert_type(accuracy_score((0, 1, 1, 0), (0, 1, 0, 0)), float)
assert_type(accuracy_score(range(3), [0, 1, 1]), float)
assert_type(accuracy_score([True, False, True], [True, True, True]), float)
assert_type(accuracy_score(["spam", "ham", "spam"], ["spam", "spam", "spam"]), float)
assert_type(accuracy_score(y_true_str, y_pred_str), float)
assert_type(accuracy_score(y_true_str.astype(np.object_), y_pred_str.astype(np.object_)), float)
assert_type(accuracy_score(y_true > 0, y_pred > 0), float)
assert_type(accuracy_score(y_true.astype(np.float32), y_pred), float)
assert_type(matthews_corrcoef(["spam", "ham", "spam"], ["spam", "spam", "ham"]), float)
assert_type(cohen_kappa_score(y_true_str, y_pred_str, labels=["a", "b"]), float)
assert_type(accuracy_score(y_true, y_pred, sample_weight=[1, 2, 1, 1, 2, 1]), float)
assert_type(accuracy_score(y_true, y_pred, sample_weight=sample_weight > 1), float)
assert_type(accuracy_score(y_true, y_pred, sample_weight=None), float)

y_complex: onp.Array1D[np.complex128]

accuracy_score(y_complex, y_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
accuracy_score([0, None, 1], [0, 1, 1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
accuracy_score({0, 1}, {0, 1})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
accuracy_score(0, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
accuracy_score(y_true, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
accuracy_score(y_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
# the weights of the samples are numbers with one dimension
accuracy_score(y_true, y_pred, sample_weight=1.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
accuracy_score(y_true, y_pred, sample_weight=[[1.0], [2.0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
accuracy_score(y_true, y_pred, sample_weight="balanced")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# and they are passed by keyword, like the other parameters
accuracy_score(y_true, y_pred, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
f1_score(y_true, y_pred, [0, 1])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###
# Multilabel targets are label indicator matrices: arrays, lists of lists, or sparse matrices.

Y_true_list: list[list[int]]
Y_pred_list: list[list[int]]

assert_type(accuracy_score(Y_true, Y_pred), float)
assert_type(accuracy_score(Y_true_sparse, Y_pred_sparse), float)
# each of the two targets can be a sparse matrix, and a list of lists
assert_type(accuracy_score(Y_true_sparse, Y_pred_list), float)
assert_type(accuracy_score(Y_true_list, Y_pred_sparse), float)
assert_type(zero_one_loss(Y_true_sparse, Y_pred_list), float)
assert_type(zero_one_loss(Y_true_list, Y_pred_sparse), float)
assert_type(hamming_loss(Y_true_sparse, Y_pred_list), float)
assert_type(hamming_loss(Y_true_list, Y_pred_sparse), float)
assert_type(multilabel_confusion_matrix(Y_true_sparse, Y_pred_list), onp.Array3D[np.int64 | np.float64])
assert_type(multilabel_confusion_matrix(Y_true_list, Y_pred_sparse), onp.Array3D[np.int64 | np.float64])
assert_type(classification_report(Y_true_sparse, Y_pred_list), str)
assert_type(classification_report(Y_true_list, Y_pred_sparse, output_dict=True), dict[str, Any])
# the default `average="binary"` is for binary targets only, so these pass another one
assert_type(f1_score(Y_true_sparse, Y_pred_list, average="samples"), float)
assert_type(f1_score(Y_true_list, Y_pred_sparse, average=None), onp.Array1D[np.float64])
assert_type(fbeta_score(Y_true_sparse, Y_pred_list, beta=2, average="micro"), float)
assert_type(fbeta_score(Y_true_list, Y_pred_sparse, beta=2, average=None), onp.Array1D[np.float64])
assert_type(jaccard_score(Y_true_sparse, Y_pred_list, average="macro"), float)
assert_type(jaccard_score(Y_true_list, Y_pred_sparse, average=None), onp.Array1D[np.float64])
assert_type(precision_score(Y_true_sparse, Y_pred_list, average="weighted"), float)
assert_type(precision_score(Y_true_list, Y_pred_sparse, average=None), onp.Array1D[np.float64])
assert_type(recall_score(Y_true_sparse, Y_pred_list, average="samples", sample_weight=sample_weight), float)
assert_type(recall_score(Y_true_list, Y_pred_sparse, average=None), onp.Array1D[np.float64])
assert_type(precision_recall_fscore_support(Y_true_sparse, Y_pred_list, average="micro"), tuple[float, float, float, None])
assert_type(
    precision_recall_fscore_support(Y_true_list, Y_pred_sparse, average=None),
    tuple[_Scores, _Scores, _Scores, onp.Array1D[np.int64 | np.float64]],
)
# the rows of a list of lists can hold different kinds of numbers
assert_type(accuracy_score([[0, 1], [1, 1]], [[1, 1], [1, 1]]), float)
assert_type(accuracy_score([[0, 1.0], [1, 1]], [[True, False], [1, 1]]), float)
assert_type(hamming_loss([[True, False], [True, True]], [[True, True], [True, True]]), float)

# the labels of an indicator matrix are numbers
accuracy_score([["a", "b"], ["b", "a"]], [["a", "b"], ["b", "b"]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
accuracy_score([[[0, 1]]], [[[0, 1]]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# The metrics that are documented with labels of one dimension reject an indicator matrix for each of the two targets,
# as a sparse matrix and as a list of lists.
confusion_matrix(Y_true_sparse, y_pred)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
confusion_matrix(y_true, Y_pred_sparse)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
confusion_matrix(Y_true_list, y_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
confusion_matrix(y_true, Y_pred_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cohen_kappa_score(Y_true_sparse, y_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cohen_kappa_score(y_true, Y_pred_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cohen_kappa_score(Y_true_list, y_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cohen_kappa_score(y_true, Y_pred_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
matthews_corrcoef(Y_true_sparse, y_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
matthews_corrcoef(y_true, Y_pred_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
matthews_corrcoef(Y_true_list, y_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
matthews_corrcoef(y_true, Y_pred_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
balanced_accuracy_score(Y_true_sparse, y_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
balanced_accuracy_score(y_true, Y_pred_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
balanced_accuracy_score(Y_true_list, y_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
balanced_accuracy_score(y_true, Y_pred_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# NOTE: `class_likelihood_ratios` is documented with these, but it only supports binary targets.
class_likelihood_ratios(Y_true_sparse, y_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
class_likelihood_ratios(y_true, Y_pred_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
class_likelihood_ratios(Y_true_list, y_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
class_likelihood_ratios(y_true, Y_pred_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# With `average=None` the result is an array, which holds the score of each label.

assert_type(f1_score(y_true, y_pred, average=None), onp.Array1D[np.float64])
assert_type(fbeta_score(y_true, y_pred, beta=0.5, average=None), onp.Array1D[np.float64])
assert_type(jaccard_score(y_true, y_pred, average=None), onp.Array1D[np.float64])
assert_type(precision_score(y_true, y_pred, average=None), onp.Array1D[np.float64])
assert_type(recall_score(y_true, y_pred, average=None), onp.Array1D[np.float64])

# also with the other parameters
assert_type(f1_score(Y_true, Y_pred, labels=[0, 2], average=None, sample_weight=sample_weight), onp.Array1D[np.float64])
assert_type(precision_score(y_true, y_pred, pos_label=0, average=None, zero_division=0.0), onp.Array1D[np.float64])

# with any other `average` it is a number
assert_type(f1_score(y_true, y_pred, average="binary"), float)
assert_type(f1_score(y_true, y_pred, average="micro"), float)
assert_type(f1_score(y_true, y_pred, average="macro"), float)
assert_type(f1_score(y_true, y_pred, average="weighted"), float)

# an `average` that can be either gives either
average: Literal["micro", "macro"] | None
assert_type(recall_score(y_true, y_pred, average=average), float | onp.Array1D[np.float64])

# the other strings are rejected, and so is a `str` that is not known
name: str
f1_score(y_true, y_pred, average="mean")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
f1_score(y_true, y_pred, average=name)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
jaccard_score(y_true, y_pred, average=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# "warn" is the default of `precision_recall_fscore_support` only
precision_score(y_true, y_pred, average="warn")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# `precision_recall_fscore_support` returns the three scores of each label and how many samples each label has,

assert_type(
    precision_recall_fscore_support(y_true, y_pred, average=None),
    tuple[_Scores, _Scores, _Scores, onp.Array1D[np.int64 | np.float64]],
)
assert_type(
    precision_recall_fscore_support(
        Y_true_sparse, Y_pred_sparse, beta=0.5, labels=[0, 2], average=None, sample_weight=sample_weight
    ),
    tuple[_Scores, _Scores, _Scores, onp.Array1D[np.int64 | np.float64]],
)
# or the averages of the scores, without the number of samples.
assert_type(precision_recall_fscore_support(y_true, y_pred, average="binary"), tuple[float, float, float, None])
assert_type(
    precision_recall_fscore_support(y_true_str, y_pred_str, pos_label="b", average="binary"), tuple[float, float, float, None]
)
assert_type(
    precision_recall_fscore_support(Y_true, Y_pred, beta=2, average="samples", warn_for=["recall"], zero_division=np.nan),
    tuple[float, float, float, None],
)
assert_type(
    precision_recall_fscore_support(y_true, y_pred, average="macro", warn_for={"f-score"}), tuple[float, float, float, None]
)

# NOTE: Without an `average` it returns the scores of each label, and warns that this will change in scikit-learn 1.12.
# That overload is deprecated, which mypy does not report with the settings of this project.
assert_type(
    precision_recall_fscore_support(y_true, y_pred),  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
    tuple[_Scores, _Scores, _Scores, onp.Array1D[np.int64 | np.float64]],
)

precision_recall_fscore_support(y_true, y_pred, average="mean")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
precision_recall_fscore_support(y_true, y_pred, average="binary", warn_for="recall")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
precision_recall_fscore_support(y_true, y_pred, beta="1", average="binary")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The confusion matrix holds the counts as integers, unless it is normalized or the samples have weights.

assert_type(confusion_matrix(y_true, y_pred), onp.Array2D[np.int64])
assert_type(confusion_matrix(y_true_str, y_pred_str, labels=["b", "a"]), onp.Array2D[np.int64])
assert_type(confusion_matrix(y_true, y_pred, labels=(0, 1), sample_weight=None, normalize=None), onp.Array2D[np.int64])
assert_type(confusion_matrix(y_true, y_pred, normalize="true"), onp.Array2D[np.float64])
assert_type(confusion_matrix(y_true, y_pred, normalize="pred"), onp.Array2D[np.float64])
assert_type(confusion_matrix(y_true, y_pred, sample_weight=sample_weight, normalize="all"), onp.Array2D[np.float64])
# the dtype then depends on the one of the weights: it is `int64` for integers, and `float64` for floats
assert_type(confusion_matrix(y_true, y_pred, sample_weight=sample_weight), onp.Array2D[np.int64 | np.float64])
assert_type(confusion_matrix(y_true, y_pred, sample_weight=[1, 2, 1, 1, 2, 1]), onp.Array2D[np.int64 | np.float64])

confusion_matrix(y_true, y_pred, normalize="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
confusion_matrix(y_true, y_pred, normalize=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
confusion_matrix(y_true, y_pred, labels={0, 1})  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
confusion_matrix(y_true, y_pred, labels=1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

# there is one matrix of 2 by 2 for each label, or for each sample
assert_type(multilabel_confusion_matrix(y_true, y_pred), onp.Array3D[np.int64 | np.float64])
assert_type(multilabel_confusion_matrix(Y_true, Y_pred, samplewise=True), onp.Array3D[np.int64 | np.float64])
assert_type(
    multilabel_confusion_matrix(Y_true_sparse, Y_pred_sparse, sample_weight=sample_weight, labels=[0, 2]),
    onp.Array3D[np.int64 | np.float64],
)
multilabel_confusion_matrix(Y_true, Y_pred, samplewise=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
multilabel_confusion_matrix(Y_true, Y_pred, normalize="true")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# The report is a text, or a `dict` with `output_dict=True`.

assert_type(classification_report(y_true, y_pred), str)
assert_type(classification_report(y_true, y_pred, output_dict=False), str)
assert_type(classification_report(y_true, y_pred, output_dict=np.False_), str)
assert_type(
    classification_report(y_true, y_pred, labels=[0, 1], target_names=["ham", "spam"], sample_weight=sample_weight, digits=3), str
)
assert_type(classification_report(y_true, y_pred, digits=np.int64(4), zero_division=0.0), str)
assert_type(classification_report(y_true, y_pred, output_dict=True), dict[str, Any])
assert_type(classification_report(y_true, y_pred, output_dict=np.True_), dict[str, Any])
assert_type(classification_report(Y_true, Y_pred, target_names=("a", "b", "c"), output_dict=True), dict[str, Any])
# the `dict` holds the scores of each label and of each average, and the accuracy
assert_type(classification_report(y_true, y_pred, target_names=["ham", "spam"], output_dict=True)["spam"]["f1-score"], Any)
assert_type(classification_report(y_true, y_pred, output_dict=True)["macro avg"]["recall"], Any)
assert_type(classification_report(y_true, y_pred, output_dict=True)["accuracy"], Any)

# a flag that is not known gives either
output_dict: bool
assert_type(classification_report(y_true, y_pred, output_dict=output_dict), str | dict[str, Any])

classification_report(y_true, y_pred, output_dict=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
classification_report(y_true, y_pred, digits=2.0)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the names are strings: the text report raises for anything else
classification_report(y_true, y_pred, target_names=[0, 1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The probabilities and the decision values have one dimension for two classes, or a column for each class.

assert_type(log_loss(y_true, Y_proba), float)
assert_type(log_loss(y_true, y_proba=y_proba), float)
assert_type(log_loss(y_true_str, y_proba, normalize=False, sample_weight=sample_weight, labels=["a", "b"]), float)
assert_type(log_loss(["spam", "ham", "spam"], [0.9, 0.2, 0.6]), float)
assert_type(log_loss(y_true, y_proba.astype(np.float32)), float)
assert_type(d2_log_loss_score(y_true, Y_proba, sample_weight=sample_weight, labels=[0, 1]), float)
assert_type(brier_score_loss(y_true, Y_proba, sample_weight=sample_weight, labels=[0, 1]), float)
assert_type(brier_score_loss(y_true_str, y_proba, pos_label="b"), float)
assert_type(brier_score_loss(y_true, y_proba, pos_label=np.int64(1), scale_by_half=True), float)
assert_type(brier_score_loss(y_true, y_proba, scale_by_half="auto"), float)
assert_type(brier_score_loss(y_true, y_proba, scale_by_half=np.False_), float)
assert_type(d2_brier_score(y_true_str, y_proba, sample_weight=sample_weight, pos_label="b"), float)
assert_type(d2_brier_score(y_true, Y_proba, labels=[0, 1]), float)
assert_type(hinge_loss(y_true, y_decision, labels=[0, 1], sample_weight=sample_weight), float)
assert_type(hinge_loss([0, 1, 2], [[1.2, -0.3, -0.9], [-0.5, 0.8, -0.2], [-1.1, -0.4, 0.7]]), float)
assert_type(brier_score_loss([0, 1, 1], [[0.9, 0.1], [0.2, 0.8], [0.4, 0.6]]), float)
assert_type(d2_brier_score([0, 1, 1], [[0.9, 0.1], [0.2, 0.8], [0.4, 0.6]]), float)
# the true labels of `log_loss` and of `d2_log_loss_score` can also be a label indicator matrix
assert_type(log_loss([[1, 0], [0, 1], [0, 1]], [[0.9, 0.1], [0.2, 0.8], [0.4, 0.6]]), float)
assert_type(d2_log_loss_score([[1, 0], [0, 1], [0, 1]], [[0.9, 0.1], [0.2, 0.8], [0.4, 0.6]]), float)

# but not a sparse one, and the probabilities cannot be sparse either
log_loss(Y_true_sparse, Y_proba)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
log_loss(y_true, Y_pred_sparse)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
d2_log_loss_score(Y_true_sparse, Y_proba)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
d2_log_loss_score(y_true, Y_pred_sparse)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the other three take the true labels in one dimension only
hinge_loss(Y_true_sparse, y_decision)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
hinge_loss(Y_true_list, y_decision)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
hinge_loss(y_true, Y_pred_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
brier_score_loss(Y_true_sparse, y_proba)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
brier_score_loss(Y_true_list, y_proba)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
brier_score_loss(y_true, Y_pred_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
d2_brier_score(Y_true_sparse, y_proba)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
d2_brier_score(Y_true_list, y_proba)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
d2_brier_score(y_true, Y_pred_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

log_loss(y_true, ["a", "b"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
log_loss(y_true, y_proba, normalize=1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
brier_score_loss(y_true, y_proba, scale_by_half="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
brier_score_loss(y_true, y_proba, scale_by_half=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
d2_brier_score(y_true, y_proba, scale_by_half=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

# the probabilities are required, although `y_proba` has a default at runtime
log_loss(y_true)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
log_loss(y_true, None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
d2_log_loss_score(y_true)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# NOTE: `y_pred` is the old name of `y_proba`. It still works, but its overload is deprecated, which mypy does not report
# with the settings of this project.
assert_type(log_loss(y_true, y_pred=y_proba), float)  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
assert_type(d2_log_loss_score(y_true, y_pred=Y_proba), float)  # pyright: ignore[reportDeprecated]  # pyrefly: ignore[deprecated]
# the two names cannot be used together
log_loss(y_true, y_proba, y_pred=y_proba)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
d2_log_loss_score(y_true, y_proba, y_pred=y_proba)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# and the only string that `y_pred` takes is its default
log_loss(y_true, y_proba, y_pred="other")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The other parameters are validated like those of an estimator.

assert_type(accuracy_score(y_true, y_pred, normalize=np.False_), float)
assert_type(balanced_accuracy_score(y_true, y_pred, adjusted=np.True_), float)
assert_type(cohen_kappa_score(y_true, y_pred, weights="quadratic"), float)
assert_type(fbeta_score(y_true, y_pred, beta=2), float)
assert_type(fbeta_score(y_true, y_pred, beta=np.float32(0.5)), float)
assert_type(fbeta_score(y_true, y_pred, beta=np.int64(2)), float)
# the scores of the positive class all take the same parameters
assert_type(jaccard_score(y_true, y_pred, labels=[0, 1], pos_label=0, sample_weight=sample_weight, zero_division=0.0), float)
assert_type(precision_score(y_true, y_pred, labels=[0, 1], pos_label=1, sample_weight=sample_weight, zero_division=1.0), float)
assert_type(
    recall_score(y_true, y_pred, labels=(0, 1), pos_label=np.int64(1), sample_weight=sample_weight, zero_division=0), float
)
assert_type(
    fbeta_score(y_true_str, y_pred_str, beta=0.5, labels=["a", "b"], pos_label="b", sample_weight=sample_weight, zero_division=1),
    float,
)
# the positive class is one of the labels
assert_type(f1_score(y_true, y_pred, pos_label=0), float)
assert_type(f1_score(y_true, y_pred, pos_label=np.int64(1)), float)
assert_type(f1_score(y_true_str, y_pred_str, pos_label="b"), float)
assert_type(precision_score(y_true > 0, y_pred > 0, pos_label=True), float)
assert_type(recall_score(y_true, y_pred, pos_label=None, average="macro"), float)
# the value of a score that is undefined
assert_type(f1_score(y_true, y_pred, zero_division="warn"), float)
assert_type(f1_score(y_true, y_pred, zero_division=0), float)
assert_type(f1_score(y_true, y_pred, zero_division=1.0), float)
assert_type(f1_score(y_true, y_pred, zero_division=np.nan), float)
assert_type(jaccard_score(y_true, y_pred, zero_division=1), float)
assert_type(cohen_kappa_score(y_true, y_pred, replace_undefined_by=0.0), float)
assert_type(cohen_kappa_score(y_true, y_pred, replace_undefined_by=np.nan), float)
assert_type(class_likelihood_ratios(y_true, y_pred, replace_undefined_by=1.0), tuple[float, float])
assert_type(class_likelihood_ratios(y_true, y_pred, replace_undefined_by=np.nan), tuple[float, float])
assert_type(class_likelihood_ratios(y_true, y_pred, replace_undefined_by={"LR+": 1.0, "LR-": 1.0}), tuple[float, float])

accuracy_score(y_true, y_pred, normalize=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
balanced_accuracy_score(y_true, y_pred, adjusted=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cohen_kappa_score(y_true, y_pred, weights="cubic")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cohen_kappa_score(y_true, y_pred, replace_undefined_by=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
class_likelihood_ratios(y_true, y_pred, replace_undefined_by="nan")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
class_likelihood_ratios(y_true, y_pred, replace_undefined_by={"LR+": "1", "LR-": 1.0})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]
f1_score(y_true, y_pred, pos_label=[1])  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
f1_score(y_true, y_pred, zero_division="nan")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
f1_score(y_true, y_pred, zero_division=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the `beta` is required, and is passed by keyword
fbeta_score(y_true, y_pred)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
fbeta_score(y_true, y_pred, 0.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
fbeta_score(y_true, y_pred, beta="1")  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# not every function has every parameter
accuracy_score(y_true, y_pred, labels=[0, 1])  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
matthews_corrcoef(y_true, y_pred, pos_label=1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
f1_score(y_true, y_pred, beta=1.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

# NOTE: These two work at runtime, but not as one would expect. A numpy scalar other than `np.float64` is used as `np.nan`
# for `zero_division`, and the result of `cohen_kappa_score` would not be a `float` if it is undefined.
f1_score(y_true, y_pred, zero_division=np.float32(1.0))  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
cohen_kappa_score(y_true, y_pred, replace_undefined_by=np.float32(0.5))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The private functions that validate the targets return them as arrays, or as sparse matrices for multilabel targets.

xp: ModuleType

assert_type(
    _check_targets(y_true, y_pred),
    tuple[
        Literal["binary", "multiclass", "multilabel-indicator"],
        onp.Array1D[_Number | np.str_],
        onp.Array1D[_Number | np.str_ | np.object_] | sp.csr_matrix[_Number] | sp.csr_array[_Number],
        onp.Array1D[_Number | np.str_ | np.object_] | sp.csr_matrix[_Number] | sp.csr_array[_Number],
        onp.Array1D[_Number] | None,
    ],
)
assert_type(
    _check_targets(Y_true_sparse, Y_pred, sample_weight, xp, "cpu")[0], Literal["binary", "multiclass", "multilabel-indicator"]
)
assert_type(
    _check_targets([[1, 0, 1], [0, 1, 1]], [[1, 0, 0], [0, 1, 1]], [1, 2])[0],
    Literal["binary", "multiclass", "multilabel-indicator"],
)
assert_type(_check_targets(y_true_str, y_pred_str, sample_weight=sample_weight, xp=xp)[1], onp.Array1D[_Number | np.str_])
_check_targets(y_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

assert_type(
    _one_hot_encoding_multiclass_target(y_true, None, xp, None), tuple[onp.Array2D[np.int64], onp.Array1D[_Number | np.str_]]
)
assert_type(
    _one_hot_encoding_multiclass_target(["a", "b", "a"], ["a", "b"], xp, "cpu"),
    tuple[onp.Array2D[np.int64], onp.Array1D[_Number | np.str_]],
)
assert_type(
    _validate_multiclass_probabilistic_prediction(y_true, Y_proba, sample_weight, [0, 1]),
    tuple[onp.Array2D[np.int64], onp.Array2D[npc.floating]],
)
assert_type(
    _validate_multiclass_probabilistic_prediction(y_true, y_proba, None, None),
    tuple[onp.Array2D[np.int64], onp.Array2D[npc.floating]],
)
# NOTE: this one needs the probabilities as an array of floats
_validate_multiclass_probabilistic_prediction(y_true, [0.9, 0.2], None, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_validate_multiclass_probabilistic_prediction(y_true, y_pred, None, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(
    _validate_binary_probabilistic_prediction(y_true, y_proba, sample_weight, 1),
    tuple[onp.Array2D[np.int64], onp.Array2D[npc.floating | npc.integer]],
)
assert_type(
    _validate_binary_probabilistic_prediction([0, 1, 1], [0.1, 0.9, 0.4], None, None),
    tuple[onp.Array2D[np.int64], onp.Array2D[npc.floating | npc.integer]],
)
assert_type(_one_hot_encoding_binary_target(y_true, 1, xp, None), onp.Array2D[np.int64])
assert_type(_one_hot_encoding_binary_target(y_true_str, "b", xp, "cpu"), onp.Array2D[np.int64])
_one_hot_encoding_binary_target([0, 1, 1], 1, xp, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the labels as `_validate_multiclass_probabilistic_prediction` returns them, with a column for each class
transformed_labels: onp.Array2D[np.int64]

assert_type(_log_loss(transformed_labels, Y_proba), float)
assert_type(_log_loss(transformed_labels, Y_proba, normalize=False, sample_weight=sample_weight), float)
_log_loss(transformed_labels, Y_proba, False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
_log_loss([[1, 0], [0, 1]], [[0.9, 0.1], [0.2, 0.8]])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# The private functions of the precision, the recall and the F-score
counts: onp.Array1D[np.int64]

assert_type(_check_zero_division("warn"), float)
assert_type(_check_zero_division(1.0), float)
assert_type(_check_zero_division(np.nan), float)
assert_type(_prf_divide(counts, counts, "precision", "predicted", None, ("precision", "recall")), onp.Array1D[npc.floating])
assert_type(
    _prf_divide(counts, counts.astype(np.float64), "recall", "true", "macro", {"recall"}, zero_division=1.0),
    onp.Array1D[npc.floating],
)
assert_type(_warn_prf("samples", "true", "Recall is", 3), None)
assert_type(_warn_prf(None, "predicted", "Precision is", 1), None)
# NOTE: The counts have to be arrays. Lists do not raise, but a denominator of zero is then not found.
_prf_divide([1, 2], [0, 4], "precision", "predicted", None, ("precision",))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_prf_divide(counts, counts, "precision", "predicted", None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

# the labels as they were passed, or the positive class with `average="binary"`
assert_type(_check_set_wise_labels(y_true, y_pred, "binary", None, 1), ToLabel1D | list[Label | None] | None)
assert_type(
    _check_set_wise_labels(Y_true_sparse, Y_pred_sparse, "micro", (0, 2), None, xp, "cpu"), ToLabel1D | list[Label | None] | None
)
_check_set_wise_labels(y_true, y_pred, "mean", None, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
