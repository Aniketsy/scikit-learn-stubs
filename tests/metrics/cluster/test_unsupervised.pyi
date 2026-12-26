from collections.abc import Callable
from typing import Literal, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn.metrics.cluster import calinski_harabasz_score, davies_bouldin_score, silhouette_samples, silhouette_score
from sklearn.metrics.cluster._unsupervised import _silhouette_reduce, check_number_of_labels

type _Coefficients = onp.Array1D[np.float32 | np.float64]
type _Distances = onp.Array1D[npc.floating]
type _Metric = Literal[
    "euclidean",
    "l2",
    "l1",
    "manhattan",
    "cityblock",
    "braycurtis",
    "canberra",
    "chebyshev",
    "correlation",
    "cosine",
    "dice",
    "hamming",
    "jaccard",
    "mahalanobis",
    "minkowski",
    "rogerstanimoto",
    "russellrao",
    "seuclidean",
    "sokalsneath",
    "sqeuclidean",
    "yule",
    "wminkowski",
    "nan_euclidean",
    "haversine",
    "precomputed",
]

# the features of the samples, and the cluster that each sample was assigned to
X: onp.Array2D[np.float64]
X_list: list[list[float]]
X_csr: sp.csr_matrix[np.float64]
X_coo: sp.coo_array[np.float64]
labels: onp.Array1D[np.int64]
labels_str: onp.Array1D[np.str_]
labels_list: list[int]
# the distances between the samples
D: onp.Array2D[np.float64]
D_list: list[list[float]]
D_csr: sp.csr_array[np.float64]
D_csr_matrix: sp.csr_matrix[np.float64]
D_coo: sp.coo_array[np.float64]
D_int: onp.Array2D[np.int64]

# the name of a metric, and functions that return the distance between two samples
metric: _Metric
manhattan: Callable[[onp.Array1D[np.float64], onp.Array1D[np.float64]], float]
minkowski: Callable[..., np.float32]
not_a_metric: Callable[[onp.Array1D[np.float64], onp.Array1D[np.float64]], str]

###
# The mean silhouette coefficient of the samples is a number.

assert_type(silhouette_score(X, labels), float)
assert_type(silhouette_score(X=X, labels=labels), float)
assert_type(silhouette_score(X, labels, metric="euclidean", sample_size=None, random_state=None), float)
# the features are numbers in two dimensions, dense or sparse
assert_type(silhouette_score(X_list, labels), float)
assert_type(silhouette_score(X.astype(np.float32), labels), float)
assert_type(silhouette_score(X > 0.5, labels), float)
assert_type(silhouette_score(X_csr, labels), float)
assert_type(silhouette_score(X_coo, labels), float)
# the labels of the clusters are numbers, booleans or strings
assert_type(silhouette_score(X, labels_list), float)
assert_type(silhouette_score(X, labels_str), float)
assert_type(silhouette_score(X, labels > 0), float)
assert_type(silhouette_score(X, ["a", "a", "b", "b", "c", "c", "a", "b"]), float)
assert_type(silhouette_score(X, (0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 0.0, 1.0)), float)

# the metric is the name of one, "precomputed" for a matrix of distances, or a function
assert_type(silhouette_score(X, labels, metric="manhattan"), float)
assert_type(silhouette_score(X, labels, metric="cosine"), float)
assert_type(silhouette_score(X, labels, metric=metric), float)
assert_type(silhouette_score(D, labels, metric="precomputed"), float)
assert_type(silhouette_score(D_list, labels, metric="precomputed"), float)
assert_type(silhouette_score(D_csr, labels, metric="precomputed"), float)
assert_type(silhouette_score(X, labels, metric=manhattan), float)
assert_type(silhouette_score(X, labels, metric=minkowski), float)
# the other keywords are passed to `pairwise_distances_chunked`, and by that to the metric
assert_type(silhouette_score(X, labels, metric="minkowski", p=1), float)
assert_type(silhouette_score(X, labels, metric=minkowski, p=1), float)
assert_type(silhouette_score(X, labels, n_jobs=1, working_memory=64), float)
assert_type(silhouette_score(X, labels, n_jobs=None, working_memory=None), float)

# it can be computed on a random sample of the data
assert_type(silhouette_score(X, labels, sample_size=6), float)
assert_type(silhouette_score(X, labels, sample_size=np.int64(6), random_state=0), float)
assert_type(silhouette_score(X, labels, sample_size=6, random_state=np.int64(0)), float)
assert_type(silhouette_score(X, labels, sample_size=6, random_state=np.random.RandomState(0)), float)
assert_type(silhouette_score(D, labels, metric="precomputed", sample_size=6, random_state=0), float)

silhouette_score(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
silhouette_score(X, labels, "euclidean")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
silhouette_score(None, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_score(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_score([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], labels)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_score(X, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_score(X, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_score(X, labels, metric="nope")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_score(X, labels, metric=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_score(X, labels, metric=not_a_metric)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_score(X, labels, sample_size=6.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_score(X, labels, sample_size="6")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_score(X, labels, sample_size=6, random_state=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_score(X, labels, sample_size=6, random_state="0")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# scikit-learn does not take the random number generators of numpy
silhouette_score(X, labels, sample_size=6, random_state=np.random.default_rng(0))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The silhouette coefficients of the samples are an array of floats.

assert_type(silhouette_samples(X, labels), _Coefficients)
assert_type(silhouette_samples(X=X, labels=labels, metric="euclidean"), _Coefficients)
assert_type(silhouette_samples(X, labels).shape, tuple[int])
assert_type(silhouette_samples(X_list, labels), _Coefficients)
# they are `float32` here
assert_type(silhouette_samples(X.astype(np.float32), labels), _Coefficients)
assert_type(silhouette_samples(X_csr, labels), _Coefficients)
assert_type(silhouette_samples(X_coo, labels), _Coefficients)
assert_type(silhouette_samples(X, labels_list), _Coefficients)
assert_type(silhouette_samples(X, labels_str), _Coefficients)
assert_type(silhouette_samples(X, ["a", "a", "b", "b", "c", "c", "a", "b"]), _Coefficients)
assert_type(silhouette_samples(X, labels, metric="manhattan"), _Coefficients)
assert_type(silhouette_samples(X, labels, metric=metric), _Coefficients)
assert_type(silhouette_samples(D, labels, metric="precomputed"), _Coefficients)
assert_type(silhouette_samples(D_csr, labels, metric="precomputed"), _Coefficients)
assert_type(silhouette_samples(X, labels, metric=manhattan), _Coefficients)
assert_type(silhouette_samples(X, labels, metric=minkowski, p=1), _Coefficients)
assert_type(silhouette_samples(X, labels, metric="minkowski", p=1), _Coefficients)
assert_type(silhouette_samples(X, labels, n_jobs=1, working_memory=64), _Coefficients)
assert_type(silhouette_samples(X, labels, n_jobs=None, working_memory=None), _Coefficients)

silhouette_samples(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
silhouette_samples(X, labels, "euclidean")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
silhouette_samples(None, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_samples(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_samples([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], labels)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_samples(X, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_samples(X, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_samples(X, labels, metric="nope")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_samples(X, labels, metric=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
silhouette_samples(X, labels, metric=not_a_metric)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The Calinski-Harabasz index and the Davies-Bouldin index are numbers.

assert_type(calinski_harabasz_score(X, labels), float)
assert_type(calinski_harabasz_score(X=X, labels=labels), float)
assert_type(calinski_harabasz_score(X_list, labels_list), float)
assert_type(calinski_harabasz_score(X.astype(np.float32), labels_str), float)
assert_type(calinski_harabasz_score(X > 0.5, labels > 0), float)
assert_type(calinski_harabasz_score(X, ["a", "a", "b", "b", "c", "c", "a", "b"]), float)
assert_type(davies_bouldin_score(X, labels), float)
assert_type(davies_bouldin_score(X=X, labels=labels), float)
assert_type(davies_bouldin_score(X_list, labels_list), float)
assert_type(davies_bouldin_score(X.astype(np.float32), labels_str), float)
assert_type(davies_bouldin_score(X > 0.5, labels > 0), float)
assert_type(davies_bouldin_score(X, ["a", "a", "b", "b", "c", "c", "a", "b"]), float)

calinski_harabasz_score(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
calinski_harabasz_score(None, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
calinski_harabasz_score(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
calinski_harabasz_score([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], labels)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
calinski_harabasz_score(X, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
calinski_harabasz_score(X, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
calinski_harabasz_score(X, labels, metric="euclidean")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
davies_bouldin_score(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
davies_bouldin_score(None, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
davies_bouldin_score(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
davies_bouldin_score([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], labels)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
davies_bouldin_score(X, [[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
davies_bouldin_score(X, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
davies_bouldin_score(X, labels, metric="euclidean")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# unlike the silhouette coefficient, these two do not take a sparse matrix
calinski_harabasz_score(X_csr, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
calinski_harabasz_score(X_coo, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
davies_bouldin_score(X_csr, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
davies_bouldin_score(X_coo, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The private functions

assert_type(check_number_of_labels(3, 8), None)
assert_type(check_number_of_labels(n_labels=3, n_samples=8), None)
assert_type(check_number_of_labels(np.int64(3), np.int32(8)), None)

check_number_of_labels(3)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
check_number_of_labels("3", 8)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_number_of_labels(None, 8)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_number_of_labels(3, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the numbers are integers
check_number_of_labels(3.0, 8)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_number_of_labels(3, 8.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the number of samples in each cluster
label_freqs: onp.Array1D[np.intp]

# the distances of each sample to its own cluster, and to the nearest other cluster
assert_type(_silhouette_reduce(D, 0, labels, label_freqs), tuple[_Distances, _Distances])
assert_type(_silhouette_reduce(D_chunk=D, start=0, labels=labels, label_freqs=label_freqs), tuple[_Distances, _Distances])
assert_type(_silhouette_reduce(D.astype(np.float32), np.int64(0), labels_list, [3, 3, 2]), tuple[_Distances, _Distances])
assert_type(_silhouette_reduce(D, 0, labels, [3.0, 3.0, 2.0]), tuple[_Distances, _Distances])
assert_type(_silhouette_reduce(D_csr, 0, labels, label_freqs), tuple[_Distances, _Distances])
assert_type(_silhouette_reduce(D_csr_matrix, 0, labels, label_freqs), tuple[_Distances, _Distances])

_silhouette_reduce(D, 0, labels)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
# the distances are an array of floats or a sparse matrix in the CSR format
_silhouette_reduce(D_list, 0, labels, label_freqs)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_silhouette_reduce(D_int, 0, labels, label_freqs)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_silhouette_reduce(D_coo, 0, labels, label_freqs)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_silhouette_reduce(None, 0, labels, label_freqs)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_silhouette_reduce(D, 0.0, labels, label_freqs)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_silhouette_reduce(D, None, labels, label_freqs)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the labels are encoded as integers
_silhouette_reduce(D, 0, labels_str, label_freqs)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_silhouette_reduce(D, 0, None, label_freqs)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_silhouette_reduce(D, 0, labels, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_silhouette_reduce(D, 0, labels, ["3", "3", "2"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
