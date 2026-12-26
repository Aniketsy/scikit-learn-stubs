from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn.metrics.cluster import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    completeness_score,
    contingency_matrix,
    expected_mutual_information,
    fowlkes_mallows_score,
    homogeneity_completeness_v_measure,
    homogeneity_score,
    mutual_info_score,
    normalized_mutual_info_score,
    pair_confusion_matrix,
    rand_score,
    v_measure_score,
)
from sklearn.metrics.cluster._supervised import _entropy, _generalized_average, check_clusterings

type _Number = npc.floating | npc.integer | np.bool
type _Labels = onp.Array1D[_Number | np.str_ | np.object_]
type _CSR[ScalarT: npc.number | np.bool] = sp.csr_matrix[ScalarT] | sp.csr_array[ScalarT]

# the class of each sample, and the cluster that it was assigned to
labels_true: onp.Array1D[np.int64]
labels_pred: onp.Array1D[np.int64]
# the same classes as strings
labels_str: onp.Array1D[np.str_]
# labels in a sparse matrix, which no function takes
labels_sparse: sp.csr_array[np.int64]
# a contingency matrix: the number of samples of each class in each cluster
contingency: onp.Array2D[np.int64]
contingency_float: onp.Array2D[np.float64]
contingency_csr: sp.csr_matrix[np.int64]
contingency_coo: sp.coo_array[np.int64]

###
# The scores are numbers.

assert_type(rand_score(labels_true, labels_pred), float)
assert_type(adjusted_rand_score(labels_true, labels_pred), float)
assert_type(homogeneity_score(labels_true, labels_pred), float)
assert_type(completeness_score(labels_true, labels_pred), float)
assert_type(v_measure_score(labels_true, labels_pred), float)
assert_type(mutual_info_score(labels_true, labels_pred), float)
assert_type(adjusted_mutual_info_score(labels_true, labels_pred), float)
assert_type(normalized_mutual_info_score(labels_true, labels_pred), float)
assert_type(fowlkes_mallows_score(labels_true, labels_pred), float)
# the homogeneity, the completeness and the V-measure at once
assert_type(homogeneity_completeness_v_measure(labels_true, labels_pred), tuple[float, float, float])

assert_type(rand_score(labels_true=labels_true, labels_pred=labels_pred), float)
assert_type(adjusted_rand_score(labels_true=labels_true, labels_pred=labels_pred), float)
assert_type(homogeneity_score(labels_true=labels_true, labels_pred=labels_pred), float)
assert_type(completeness_score(labels_true=labels_true, labels_pred=labels_pred), float)
assert_type(v_measure_score(labels_true=labels_true, labels_pred=labels_pred, beta=1.0), float)
assert_type(mutual_info_score(labels_true=labels_true, labels_pred=labels_pred, contingency=None), float)
assert_type(adjusted_mutual_info_score(labels_true=labels_true, labels_pred=labels_pred, average_method="arithmetic"), float)
assert_type(normalized_mutual_info_score(labels_true=labels_true, labels_pred=labels_pred, average_method="arithmetic"), float)
assert_type(fowlkes_mallows_score(labels_true=labels_true, labels_pred=labels_pred), float)
assert_type(
    homogeneity_completeness_v_measure(labels_true=labels_true, labels_pred=labels_pred, beta=1.0), tuple[float, float, float]
)

# the labels of the classes and of the clusters are numbers, booleans or strings
assert_type(rand_score(["a", "a", "b", "b"], [0, 0, 1, 1]), float)
assert_type(rand_score([0, 0, 1, 1], ["a", "a", "b", "b"]), float)
assert_type(adjusted_rand_score(["a", "a", "b", "b"], [0, 0, 1, 1]), float)
assert_type(adjusted_rand_score([0, 0, 1, 1], ["a", "a", "b", "b"]), float)
assert_type(homogeneity_score(["a", "a", "b", "b"], [0, 0, 1, 1]), float)
assert_type(homogeneity_score([0, 0, 1, 1], ["a", "a", "b", "b"]), float)
assert_type(completeness_score(["a", "a", "b", "b"], [0, 0, 1, 1]), float)
assert_type(completeness_score([0, 0, 1, 1], ["a", "a", "b", "b"]), float)
assert_type(v_measure_score(["a", "a", "b", "b"], [0, 0, 1, 1]), float)
assert_type(v_measure_score([0, 0, 1, 1], ["a", "a", "b", "b"]), float)
assert_type(mutual_info_score(["a", "a", "b", "b"], [0, 0, 1, 1]), float)
assert_type(mutual_info_score([0, 0, 1, 1], ["a", "a", "b", "b"]), float)
assert_type(adjusted_mutual_info_score(["a", "a", "b", "b"], [0, 0, 1, 1]), float)
assert_type(adjusted_mutual_info_score([0, 0, 1, 1], ["a", "a", "b", "b"]), float)
assert_type(normalized_mutual_info_score(["a", "a", "b", "b"], [0, 0, 1, 1]), float)
assert_type(normalized_mutual_info_score([0, 0, 1, 1], ["a", "a", "b", "b"]), float)
assert_type(fowlkes_mallows_score(["a", "a", "b", "b"], [0, 0, 1, 1]), float)
assert_type(fowlkes_mallows_score([0, 0, 1, 1], ["a", "a", "b", "b"]), float)
assert_type(homogeneity_completeness_v_measure(["a", "a", "b", "b"], [0, 0, 1, 1]), tuple[float, float, float])
assert_type(homogeneity_completeness_v_measure([0, 0, 1, 1], ["a", "a", "b", "b"]), tuple[float, float, float])
# in a list, a tuple or an array
assert_type(rand_score(labels_str, labels_pred), float)
assert_type(adjusted_rand_score((0, 0, 1, 1), [True, True, False, False]), float)
assert_type(adjusted_rand_score(labels_true > 0, labels_pred.astype(np.int32)), float)
assert_type(adjusted_mutual_info_score(labels_str.astype(np.object_), range(6)), float)
assert_type(normalized_mutual_info_score([0.0, 0.0, 1.0, 1.0], (2.0, 2.0, 3.0, 3.0)), float)

rand_score(labels_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
adjusted_rand_score(labels_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
homogeneity_score(labels_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
completeness_score(labels_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
v_measure_score(labels_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
mutual_info_score(labels_true)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
adjusted_mutual_info_score(labels_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
normalized_mutual_info_score(labels_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
fowlkes_mallows_score(labels_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
homogeneity_completeness_v_measure(labels_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
rand_score(labels_true, labels_pred, labels_pred)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
fowlkes_mallows_score(labels_true, labels_pred, sparse=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# the labels cannot be `None`,
rand_score(None, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
rand_score(labels_true, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
adjusted_rand_score(None, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
adjusted_rand_score(labels_true, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_score(None, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_score(labels_true, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
completeness_score(None, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
completeness_score(labels_true, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
v_measure_score(None, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
v_measure_score(labels_true, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
adjusted_mutual_info_score(None, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
adjusted_mutual_info_score(labels_true, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
normalized_mutual_info_score(None, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
normalized_mutual_info_score(labels_true, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
fowlkes_mallows_score(None, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
fowlkes_mallows_score(labels_true, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_completeness_v_measure(None, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_completeness_v_measure(labels_true, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# they have one dimension,
rand_score([[0, 1], [1, 0]], labels_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
rand_score(labels_true, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
adjusted_rand_score([[0, 1], [1, 0]], labels_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
adjusted_rand_score(labels_true, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_score([[0, 1], [1, 0]], labels_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_score(labels_true, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
completeness_score([[0, 1], [1, 0]], labels_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
completeness_score(labels_true, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
v_measure_score([[0, 1], [1, 0]], labels_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
v_measure_score(labels_true, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mutual_info_score([[0, 1], [1, 0]], labels_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mutual_info_score(labels_true, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
adjusted_mutual_info_score([[0, 1], [1, 0]], labels_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
adjusted_mutual_info_score(labels_true, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
normalized_mutual_info_score([[0, 1], [1, 0]], labels_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
normalized_mutual_info_score(labels_true, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
fowlkes_mallows_score([[0, 1], [1, 0]], labels_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
fowlkes_mallows_score(labels_true, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_completeness_v_measure([[0, 1], [1, 0]], labels_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_completeness_v_measure(labels_true, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# and they are not a sparse matrix
rand_score(labels_sparse, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
rand_score(labels_true, labels_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
adjusted_rand_score(labels_sparse, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
adjusted_rand_score(labels_true, labels_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_score(labels_sparse, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_score(labels_true, labels_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
completeness_score(labels_sparse, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
completeness_score(labels_true, labels_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
v_measure_score(labels_sparse, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
v_measure_score(labels_true, labels_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mutual_info_score(labels_sparse, labels_pred)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mutual_info_score(labels_true, labels_sparse)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
adjusted_mutual_info_score(labels_sparse, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
adjusted_mutual_info_score(labels_true, labels_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
normalized_mutual_info_score(labels_sparse, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
normalized_mutual_info_score(labels_true, labels_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
fowlkes_mallows_score(labels_sparse, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
fowlkes_mallows_score(labels_true, labels_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_completeness_v_measure(labels_sparse, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_completeness_v_measure(labels_true, labels_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# `beta` weights the homogeneity against the completeness in the V-measure.

assert_type(v_measure_score(labels_true, labels_pred, beta=0.5), float)
assert_type(v_measure_score(labels_true, labels_pred, beta=2), float)
assert_type(v_measure_score(labels_true, labels_pred, beta=np.float32(0.5)), float)
assert_type(v_measure_score(labels_true, labels_pred, beta=np.int64(2)), float)
assert_type(homogeneity_completeness_v_measure(labels_true, labels_pred, beta=0.5), tuple[float, float, float])
assert_type(homogeneity_completeness_v_measure(labels_true, labels_pred, beta=2), tuple[float, float, float])
assert_type(homogeneity_completeness_v_measure(labels_true, labels_pred, beta=np.float32(0.5)), tuple[float, float, float])
assert_type(homogeneity_completeness_v_measure(labels_true, labels_pred, beta=np.int64(2)), tuple[float, float, float])

v_measure_score(labels_true, labels_pred, 0.5)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
v_measure_score(labels_true, labels_pred, beta=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
v_measure_score(labels_true, labels_pred, beta="1.0")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_completeness_v_measure(labels_true, labels_pred, 0.5)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
homogeneity_completeness_v_measure(labels_true, labels_pred, beta=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
homogeneity_completeness_v_measure(labels_true, labels_pred, beta="1.0")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the homogeneity and the completeness themselves have no `beta`
homogeneity_score(labels_true, labels_pred, beta=0.5)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
completeness_score(labels_true, labels_pred, beta=0.5)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# The mutual information is normalized by a mean of the entropies of the two labelings, and `average_method` names it.

assert_type(adjusted_mutual_info_score(labels_true, labels_pred, average_method="min"), float)
assert_type(adjusted_mutual_info_score(labels_true, labels_pred, average_method="geometric"), float)
assert_type(adjusted_mutual_info_score(labels_true, labels_pred, average_method="arithmetic"), float)
assert_type(adjusted_mutual_info_score(labels_true, labels_pred, average_method="max"), float)
assert_type(normalized_mutual_info_score(labels_true, labels_pred, average_method="min"), float)
assert_type(normalized_mutual_info_score(labels_true, labels_pred, average_method="geometric"), float)
assert_type(normalized_mutual_info_score(labels_true, labels_pred, average_method="arithmetic"), float)
assert_type(normalized_mutual_info_score(labels_true, labels_pred, average_method="max"), float)

adjusted_mutual_info_score(labels_true, labels_pred, "max")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
adjusted_mutual_info_score(labels_true, labels_pred, average_method="harmonic")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
adjusted_mutual_info_score(labels_true, labels_pred, average_method=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
normalized_mutual_info_score(labels_true, labels_pred, "max")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
normalized_mutual_info_score(labels_true, labels_pred, average_method="harmonic")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
normalized_mutual_info_score(labels_true, labels_pred, average_method=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the mutual information itself is not normalized
mutual_info_score(labels_true, labels_pred, average_method="max")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###
# The mutual information can also be computed from a contingency matrix. The labels are not used then.

assert_type(mutual_info_score(None, None, contingency=contingency), float)
assert_type(mutual_info_score(labels_true=None, labels_pred=None, contingency=contingency), float)
assert_type(mutual_info_score(labels_true, labels_pred, contingency=contingency), float)
assert_type(mutual_info_score(labels_true, None, contingency=contingency), float)
assert_type(mutual_info_score(None, labels_pred, contingency=contingency), float)
assert_type(mutual_info_score(labels_str, labels_str, contingency=contingency), float)
# the matrix is dense or sparse, and its counts are converted to integers
assert_type(mutual_info_score(None, None, contingency=[[2, 0], [0, 2]]), float)
assert_type(mutual_info_score(None, None, contingency=[[2.0, 0.0], [0.0, 2.0]]), float)
assert_type(mutual_info_score(None, None, contingency=contingency_float), float)
assert_type(mutual_info_score(None, None, contingency=contingency_csr), float)
assert_type(mutual_info_score(None, None, contingency=contingency_coo), float)
assert_type(mutual_info_score(None, None, contingency=contingency_matrix(labels_true, labels_pred)), float)
assert_type(mutual_info_score(None, None, contingency=contingency_matrix(labels_true, labels_pred, sparse=True)), float)

# without one, the labels are needed
mutual_info_score(None, None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mutual_info_score(None, None, contingency=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mutual_info_score(None, labels_pred)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mutual_info_score(labels_true, None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
mutual_info_score(None, None, contingency)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
mutual_info_score(labels_true, labels_pred, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
mutual_info_score(None, None, contingency=[2, 2])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mutual_info_score(None, None, contingency=[["a", "b"], ["c", "d"]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mutual_info_score(None, None, contingency=labels_str)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mutual_info_score([[0, 1], [1, 0]], None, contingency=contingency)  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mutual_info_score(None, [[0, 1], [1, 0]], contingency=contingency)  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mutual_info_score(labels_sparse, None, contingency=contingency)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
mutual_info_score(None, labels_sparse, contingency=contingency)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# A contingency matrix holds the number of samples of each class in each cluster, as `int64`.

assert_type(contingency_matrix(labels_true, labels_pred), onp.Array2D[np.int64])
assert_type(contingency_matrix(labels_true=labels_true, labels_pred=labels_pred), onp.Array2D[np.int64])
assert_type(contingency_matrix(["a", "a", "b", "b"], [0, 0, 1, 1]), onp.Array2D[np.int64])
assert_type(contingency_matrix([0, 0, 1, 1], ["a", "a", "b", "b"]), onp.Array2D[np.int64])
assert_type(contingency_matrix(labels_true, labels_pred, eps=None, sparse=False, dtype=np.int64), onp.Array2D[np.int64])
assert_type(contingency_matrix(labels_true, labels_pred, dtype="int64"), onp.Array2D[np.int64])
assert_type(contingency_matrix(labels_true, labels_pred, dtype=np.dtype(np.int64)), onp.Array2D[np.int64])
assert_type(contingency_matrix(labels_true, labels_pred).shape, tuple[int, int])

# it is a CSR matrix with `sparse=True`, or a CSR array with `sklearn.set_config(sparse_interface="sparray")`
assert_type(contingency_matrix(labels_true, labels_pred, sparse=True), _CSR[np.int64])
assert_type(contingency_matrix(labels_true, labels_pred, eps=None, sparse=True, dtype=np.int64), _CSR[np.int64])
assert_type(contingency_matrix(["a", "a", "b", "b"], [0, 0, 1, 1], sparse=True), _CSR[np.int64])
assert_type(contingency_matrix([0, 0, 1, 1], ["a", "a", "b", "b"], sparse=True), _CSR[np.int64])

# the counts have another dtype if one is passed
assert_type(contingency_matrix(labels_true, labels_pred, dtype=np.float64), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, dtype=np.float32), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, dtype=np.int32), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, dtype=np.bool), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, dtype=float), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, dtype=int), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, dtype=bool), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, dtype="float32"), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, dtype=np.dtype(np.float32)), onp.Array2D[Any])
assert_type(contingency_matrix(["a", "a", "b", "b"], [0, 0, 1, 1], dtype=np.float64), onp.Array2D[Any])
assert_type(contingency_matrix([0, 0, 1, 1], ["a", "a", "b", "b"], dtype=np.float64), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, sparse=True, dtype=np.float64), _CSR[Any])
assert_type(contingency_matrix(labels_true, labels_pred, sparse=True, dtype=float), _CSR[Any])
assert_type(contingency_matrix(labels_true, labels_pred, sparse=True, dtype="float32"), _CSR[Any])
assert_type(contingency_matrix(labels_true, labels_pred, sparse=True, dtype=np.dtype(np.float32)), _CSR[Any])
assert_type(contingency_matrix(["a", "a", "b", "b"], [0, 0, 1, 1], sparse=True, dtype=np.float64), _CSR[Any])
assert_type(contingency_matrix([0, 0, 1, 1], ["a", "a", "b", "b"], sparse=True, dtype=np.float64), _CSR[Any])

# and `eps` is added to the counts of a dense matrix, which makes them floats unless it is an integer
assert_type(contingency_matrix(labels_true, labels_pred, eps=0.1), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, eps=1), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, eps=np.float32(0.5)), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, eps=np.int64(1)), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, eps=0.1, sparse=False), onp.Array2D[Any])
assert_type(contingency_matrix(labels_true, labels_pred, eps=0.1, dtype=np.float32), onp.Array2D[Any])

# whether the matrix is sparse is not always known
sparse: bool

assert_type(contingency_matrix(labels_true, labels_pred, sparse=sparse), onp.Array2D[Any] | _CSR[Any])
assert_type(contingency_matrix(labels_true, labels_pred, sparse=np.True_), onp.Array2D[Any] | _CSR[Any])
assert_type(contingency_matrix(labels_true, labels_pred, eps=None, sparse=sparse), onp.Array2D[Any] | _CSR[Any])
assert_type(contingency_matrix(labels_true, labels_pred, sparse=sparse, dtype=np.float32), onp.Array2D[Any] | _CSR[Any])
assert_type(contingency_matrix(labels_true, labels_pred, sparse=sparse, dtype="float32"), onp.Array2D[Any] | _CSR[Any])
assert_type(contingency_matrix(["a", "a", "b", "b"], [0, 0, 1, 1], sparse=sparse), onp.Array2D[Any] | _CSR[Any])
assert_type(contingency_matrix([0, 0, 1, 1], ["a", "a", "b", "b"], sparse=sparse), onp.Array2D[Any] | _CSR[Any])

contingency_matrix(labels_true)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, 0.1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, None, sparse=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, None, sparse=True, dtype=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, None, sparse=sparse)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(None, labels_pred)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix([[0, 1], [1, 0]], labels_pred)  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_sparse, labels_pred)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_sparse)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix([[0, 1], [1, 0]], labels_pred, sparse=True)  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, [[0, 1], [1, 0]], sparse=True)  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_sparse, labels_pred, sparse=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_sparse, sparse=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix([[0, 1], [1, 0]], labels_pred, sparse=True, dtype=np.float64)  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, [[0, 1], [1, 0]], sparse=True, dtype=np.float64)  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_sparse, labels_pred, sparse=True, dtype=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_sparse, sparse=True, dtype=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(None, labels_pred, sparse=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, None, sparse=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(None, labels_pred, dtype=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, None, dtype=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(None, labels_pred, sparse=True, dtype=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, None, sparse=True, dtype=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(None, labels_pred, sparse=sparse)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, None, sparse=sparse)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix([[0, 1], [1, 0]], labels_pred, sparse=sparse)  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, [[0, 1], [1, 0]], sparse=sparse)  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_sparse, labels_pred, sparse=sparse)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_sparse, sparse=sparse)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, sparse=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, sparse=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, eps="a")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# `eps` cannot be combined with `sparse=True`
contingency_matrix(labels_true, labels_pred, eps=0.1, sparse=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, eps=0.1, sparse=True, dtype=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, eps=0.1, sparse=sparse)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the dtype is one of numbers. `None` is not the default: it would give `float64`
contingency_matrix(labels_true, labels_pred, dtype=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, dtype=object)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, dtype=np.str_)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, dtype=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, sparse=True, dtype=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, sparse=True, dtype=object)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, sparse=sparse, dtype=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
contingency_matrix(labels_true, labels_pred, sparse=sparse, dtype=object)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The pair confusion matrix counts the pairs of samples that are in the same or in different clusters. It is 2 by 2.

assert_type(pair_confusion_matrix(labels_true, labels_pred), onp.Array2D[np.int64])
assert_type(pair_confusion_matrix(labels_true=labels_true, labels_pred=labels_pred), onp.Array2D[np.int64])
assert_type(pair_confusion_matrix(["a", "a", "b", "b"], [0, 0, 1, 1]), onp.Array2D[np.int64])
assert_type(pair_confusion_matrix([0, 0, 1, 1], ["a", "a", "b", "b"]), onp.Array2D[np.int64])
assert_type(pair_confusion_matrix(labels_true, labels_pred).shape, tuple[int, int])

pair_confusion_matrix(labels_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
pair_confusion_matrix(None, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pair_confusion_matrix(labels_true, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pair_confusion_matrix([[0, 1], [1, 0]], labels_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pair_confusion_matrix(labels_true, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pair_confusion_matrix(labels_sparse, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pair_confusion_matrix(labels_true, labels_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The expected mutual information of two random labelings is computed from a contingency matrix, by a Cython function.

assert_type(expected_mutual_information(contingency, 6), float)
assert_type(expected_mutual_information(contingency=contingency, n_samples=6), float)
assert_type(expected_mutual_information(contingency_csr, np.int64(6)), float)
assert_type(expected_mutual_information(contingency_coo, labels_true.shape[0]), float)
assert_type(expected_mutual_information(contingency_float, 6), float)
assert_type(expected_mutual_information(contingency > 0, 6), float)
assert_type(expected_mutual_information(contingency_matrix(labels_true, labels_pred, sparse=True), 6), float)

expected_mutual_information(contingency)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
expected_mutual_information(None, 6)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
expected_mutual_information(contingency, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
expected_mutual_information(contingency, "6")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the matrix is not converted to an array, and it has two dimensions
expected_mutual_information([[2, 0], [0, 2]], 4)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
expected_mutual_information(labels_true, 6)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
expected_mutual_information(labels_str, 6)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the number of samples is an integer
expected_mutual_information(contingency, 6.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The private functions

assert_type(check_clusterings(labels_true, labels_pred), tuple[_Labels, _Labels])
assert_type(check_clusterings(labels_true=labels_true, labels_pred=labels_pred), tuple[_Labels, _Labels])
assert_type(check_clusterings(["a", "a", "b", "b"], [0, 0, 1, 1]), tuple[_Labels, _Labels])
assert_type(check_clusterings([0, 0, 1, 1], ["a", "a", "b", "b"]), tuple[_Labels, _Labels])
assert_type(check_clusterings(labels_str, labels_true > 0)[0], _Labels)

check_clusterings(labels_true)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
check_clusterings(None, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_clusterings(labels_true, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_clusterings([[0, 1], [1, 0]], labels_pred)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_clusterings(labels_true, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_clusterings(labels_sparse, labels_pred)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_clusterings(labels_true, labels_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the mean of two entropies
assert_type(_generalized_average(0.5, 1.5, "min"), float)
assert_type(_generalized_average(0.5, 1.5, "geometric"), float)
assert_type(_generalized_average(0.5, 1.5, "arithmetic"), float)
assert_type(_generalized_average(0.5, 1.5, "max"), float)
assert_type(_generalized_average(U=0.5, V=1.5, average_method="max"), float)
assert_type(_generalized_average(np.float64(0.5), np.float64(1.5), "max"), float)

_generalized_average(0.5, 1.5)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_generalized_average(0.5, 1.5, "harmonic")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_generalized_average(0.5, 1.5, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_generalized_average("0.5", 1.5, "min")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_generalized_average(0.5, "1.5", "min")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_generalized_average(None, 1.5, "min")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_generalized_average(0.5, None, "min")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# "min" and "max" return one of the two, and an `np.float32` is not a `float`
_generalized_average(np.float32(0.5), 1.5, "min")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_generalized_average(0.5, np.float32(1.5), "min")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the entropy of a labeling
assert_type(_entropy(labels_true), float)
assert_type(_entropy(labels=labels_str), float)
assert_type(_entropy([0, 0, 1, 1]), float)
assert_type(_entropy(["a", "a", "b", "b"]), float)

_entropy()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_entropy(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_entropy(labels_sparse)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_entropy([[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
