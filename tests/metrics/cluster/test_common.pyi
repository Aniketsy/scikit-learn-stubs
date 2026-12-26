from typing import assert_type

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

import sklearn.metrics.cluster
from sklearn.metrics.cluster import *

# the class of each sample, and the cluster that it was assigned to
labels_true: list[int]
labels_pred: list[int]
# the features of the samples
X: list[list[float]]
# two sets of biclusters
a: tuple[list[list[bool]], list[list[bool]]]
b: tuple[list[list[bool]], list[list[bool]]]

###
# A star-import brings all the metrics: those that compare the clusters to the classes of the samples,

assert_type(adjusted_mutual_info_score(labels_true, labels_pred), float)
assert_type(adjusted_rand_score(labels_true, labels_pred), float)
assert_type(completeness_score(labels_true, labels_pred), float)
assert_type(contingency_matrix(labels_true, labels_pred), onp.Array2D[np.int64])
assert_type(expected_mutual_information(contingency_matrix(labels_true, labels_pred), 6), float)
assert_type(fowlkes_mallows_score(labels_true, labels_pred), float)
assert_type(homogeneity_completeness_v_measure(labels_true, labels_pred), tuple[float, float, float])
assert_type(homogeneity_score(labels_true, labels_pred), float)
assert_type(mutual_info_score(labels_true, labels_pred), float)
assert_type(normalized_mutual_info_score(labels_true, labels_pred), float)
assert_type(pair_confusion_matrix(labels_true, labels_pred), onp.Array2D[np.int64])
assert_type(rand_score(labels_true, labels_pred), float)
assert_type(v_measure_score(labels_true, labels_pred), float)

# those that only use the data and the clusters,
assert_type(calinski_harabasz_score(X, labels_pred), float)
assert_type(davies_bouldin_score(X, labels_pred), float)
assert_type(silhouette_samples(X, labels_pred), onp.Array1D[np.float32 | np.float64])
assert_type(silhouette_score(X, labels_pred), float)

# and the one for biclusters.
assert_type(consensus_score(a, b), float)

# the same functions as attributes of the package
assert_type(sklearn.metrics.cluster.adjusted_rand_score(labels_true, labels_pred), float)
assert_type(
    sklearn.metrics.cluster.contingency_matrix(labels_true, labels_pred, sparse=True),
    sp.csr_matrix[np.int64] | sp.csr_array[np.int64],
)
assert_type(sklearn.metrics.cluster.silhouette_score(X, labels_pred), float)
assert_type(sklearn.metrics.cluster.consensus_score(a, b), float)
assert_type(sklearn.metrics.cluster.__all__, list[str])

###
# The other names of the modules are not included in a star-import.

check_clusterings  # type: ignore[name-defined]  # pyright: ignore[reportUndefinedVariable]  # pyrefly: ignore[unknown-name]
check_number_of_labels  # type: ignore[name-defined]  # pyright: ignore[reportUndefinedVariable]  # pyrefly: ignore[unknown-name]

# this package is stubbed completely, so a name that is missing is an error
sklearn.metrics.cluster.check_clusterings  # type: ignore[attr-defined]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # pyrefly: ignore[missing-attribute]
sklearn.metrics.cluster.does_not_exist  # type: ignore[attr-defined]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # pyrefly: ignore[missing-attribute]
