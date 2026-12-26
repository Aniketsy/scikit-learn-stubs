from collections.abc import Callable
from typing import Literal

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Int, Sparse, ToLabel1D, ToRandomState

# The names in `sklearn.metrics.pairwise._VALID_METRICS`, and "precomputed" for a matrix of distances
# TODO: move this to the stub of `sklearn.metrics.pairwise` once that exists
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
# A function that returns the distance between two samples. It is called with the two rows of `X`, which are arrays (or
# sparse matrices with one row if `X` is sparse), and with the `**kwds`.
type _MetricFunc = Callable[..., onp.ToFloat]

###

def check_number_of_labels(n_labels: Int, n_samples: Int) -> None: ...

# NOTE: `X` holds the features of the samples, or with `metric="precomputed"` the distances between them. The labels are
# those of the clusters: numbers, booleans or strings.
# NOTE: The `**kwds` are passed to `sklearn.metrics.pairwise_distances_chunked`, which takes `n_jobs` and `working_memory`
# and passes the other ones to the metric, e.g. the `p` of "minkowski".
def silhouette_score(
    X: onp.ToFloat2D | Sparse,
    labels: ToLabel1D,
    *,
    metric: _Metric | _MetricFunc = "euclidean",
    sample_size: Int | None = None,
    random_state: ToRandomState | None = None,
    **kwds: object,
) -> float: ...

# NOTE: This one needs the distances as an array of floats or as a sparse matrix in the CSR format, and the labels encoded
# as the integers from 0 on. It returns the distances with the dtype that they came with.
def _silhouette_reduce(
    D_chunk: onp.Array2D[npc.floating] | sp.csr_matrix[npc.floating] | sp.csr_array[npc.floating],
    start: Int,
    labels: onp.ToInt1D,
    label_freqs: onp.ToFloat1D,
) -> tuple[onp.Array1D[npc.floating], onp.Array1D[npc.floating]]: ...

# NOTE: The coefficients are `float64`. They are only `float32` if `X` is `float32` and the metric keeps that dtype, as
# e.g. "euclidean" and "precomputed" do.
def silhouette_samples(
    X: onp.ToFloat2D | Sparse, labels: ToLabel1D, *, metric: _Metric | _MetricFunc = "euclidean", **kwds: object
) -> onp.Array1D[np.float32 | np.float64]: ...

# NOTE: Unlike the silhouette coefficient, these two do not take a sparse matrix.
def calinski_harabasz_score(X: onp.ToFloat2D, labels: ToLabel1D) -> float: ...
def davies_bouldin_score(X: onp.ToFloat2D, labels: ToLabel1D) -> float: ...
