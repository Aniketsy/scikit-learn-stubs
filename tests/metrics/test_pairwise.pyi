from collections.abc import Callable, Generator
from types import ModuleType
from typing import Any, Literal, Protocol, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Sparse
from sklearn.metrics import (
    euclidean_distances,
    nan_euclidean_distances,
    pairwise_distances,
    pairwise_distances_argmin,
    pairwise_distances_argmin_min,
    pairwise_distances_chunked,
    pairwise_kernels,
)
from sklearn.metrics.pairwise import (
    KERNEL_PARAMS,
    PAIRED_DISTANCES,
    PAIRWISE_BOOLEAN_FUNCTIONS,
    PAIRWISE_DISTANCE_FUNCTIONS,
    PAIRWISE_KERNEL_FUNCTIONS,
    _NAN_METRICS,
    _VALID_METRICS,
    _argmin_min_reduce,
    _argmin_reduce,
    _check_chunk_size,
    _euclidean_distances,
    _euclidean_distances_upcast,
    _find_floating_dtype_allow_sparse,
    _pairwise_callable,
    _parallel_pairwise,
    _precompute_metric_params,
    _return_float_dtype,
    _transposed_dist_wrapper,
    additive_chi2_kernel,
    check_paired_arrays,
    check_pairwise_arrays,
    chi2_kernel,
    cosine_distances,
    cosine_similarity,
    distance_metrics,
    haversine_distances,
    kernel_metrics,
    laplacian_kernel,
    linear_kernel,
    manhattan_distances,
    paired_cosine_distances,
    paired_distances,
    paired_euclidean_distances,
    paired_manhattan_distances,
    polynomial_kernel,
    rbf_kernel,
    sigmoid_kernel,
)

type _Float1D = onp.Array1D[np.float32 | np.float64]
type _Float2D = onp.Array2D[np.float32 | np.float64]
type _Float64_2D = onp.Array2D[np.float64]
type _Indices = onp.Array1D[np.intp]
type _CSR = sp.csr_matrix[np.float32 | np.float64] | sp.csr_array[np.float32 | np.float64]
type _Checked = onp.ArrayND[Any] | Any

type _MetricName = Literal[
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
]
type _Metric = _MetricName | Literal["precomputed"]
type _ArgminMetric = _MetricName | Literal["infinity", "p", "sokalmichener"]
type _PairedMetric = Literal["cosine", "euclidean", "l2", "l1", "manhattan", "cityblock"]
type _KernelName = Literal["additive_chi2", "chi2", "linear", "polynomial", "poly", "rbf", "laplacian", "sigmoid", "cosine"]
type _Kernel = _KernelName | Literal["precomputed"]

# the features of two sets of samples
X: onp.Array2D[np.float64]
Y: onp.Array2D[np.float64]
X_list: list[list[float]]
X_f32: onp.Array2D[np.float32]
X_int: onp.Array2D[np.int64]
X_bool: onp.Array2D[np.bool]
X_csr: sp.csr_matrix[np.float64]
Y_csr: sp.csr_matrix[np.float64]
X_coo: sp.coo_array[np.float64]
# features that are either an array or sparse
X_any: onp.ToFloat2D | Sparse
# features of an unknown dtype
X_unknown: onp.ArrayND[Any]
X_csr_unknown: sp.csr_matrix[Any]
# a third set, with as many samples as `X`
Z: onp.Array2D[np.float64]
Z_csr: sp.csr_matrix[np.float64]
# the squared norms of the samples of `X` and of `Y`
XX: onp.Array1D[np.float64]
XX_list: list[float]
XX_column: onp.Array2D[np.float64]
YY: onp.Array1D[np.float64]
YY_row: list[list[float]]
YY_list: list[float]
XX_rows: list[list[float]]
# the distances between the samples of `X`, which are used as the values of a kernel as well
D: onp.Array2D[np.float64]
D_list: list[list[float]]
D_f32: onp.Array2D[np.float32]
D_csr: sp.csr_matrix[np.float64]
D_coo: sp.coo_array[np.float64]
D_any: onp.ToFloat2D | Sparse
D_unknown: onp.ArrayND[Any]
D_csr_unknown: sp.csr_matrix[Any]
# samples that are not numbers
words: list[str]
words_array: onp.Array1D[np.str_]

# the names of the metrics and of the kernels
metric_name: _MetricName
metric: _Metric
argmin_metric: _ArgminMetric
paired_metric: _PairedMetric
kernel_name: _KernelName
kernel: _Kernel
# functions that return the distance between two samples, or the value of a kernel for them
manhattan: Callable[[onp.Array1D[np.float64], onp.Array1D[np.float64]], float]
minkowski: Callable[..., np.float32]
edit_distance: Callable[[str, str], int]
# a function without annotations
untyped: Callable[[Any, Any], Any]

# a function with a parameter of its own, which is passed by keyword
class _Weighted(Protocol):
    def __call__(self, a: onp.Array1D[np.float64], b: onp.Array1D[np.float64], /, *, w: float) -> float: ...

weighted: _Weighted
not_a_metric: Callable[[onp.Array1D[np.float64], onp.Array1D[np.float64]], str]
flag: bool

###
# The euclidean distances between the samples of `X` and those of `Y` are an array of floats with two dimensions.

assert_type(euclidean_distances(X), _Float2D)
assert_type(euclidean_distances(X, Y), _Float2D)
assert_type(euclidean_distances(X=X, Y=Y), _Float2D)
assert_type(euclidean_distances(X, None), _Float2D)
assert_type(euclidean_distances(X, Y, Y_norm_squared=None, squared=False, X_norm_squared=None), _Float2D)
assert_type(euclidean_distances(X, Y).shape, tuple[int, int])
# the data are numbers in two dimensions, dense or sparse
assert_type(euclidean_distances(X_list, X_list), _Float2D)
assert_type(euclidean_distances([[0, 1], [1, 1.5]], [[1, 0]]), _Float2D)
assert_type(euclidean_distances(X_int, X_bool), _Float2D)
assert_type(euclidean_distances(X_csr, Y_csr), _Float2D)
assert_type(euclidean_distances(X_coo, Y), _Float2D)
assert_type(euclidean_distances(X, Y_csr), _Float2D)
assert_type(euclidean_distances(X_any, X_any), _Float2D)
# they are `float32` here
assert_type(euclidean_distances(X_f32, X_f32), _Float2D)
# the squared norms of the samples have one or two dimensions
assert_type(euclidean_distances(X, Y, X_norm_squared=XX, Y_norm_squared=YY), _Float2D)
assert_type(euclidean_distances(X, Y, X_norm_squared=XX_list), _Float2D)
assert_type(euclidean_distances(X, Y, X_norm_squared=XX_column), _Float2D)
assert_type(euclidean_distances(X, Y, Y_norm_squared=YY_row), _Float2D)
assert_type(euclidean_distances(X, Y, Y_norm_squared=YY_list), _Float2D)
assert_type(euclidean_distances(X, Y, X_norm_squared=XX_rows), _Float2D)
assert_type(euclidean_distances(X, Y, squared=True), _Float2D)
assert_type(euclidean_distances(X, Y, squared=np.True_), _Float2D)

euclidean_distances()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
euclidean_distances(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, Y, True)  # type: ignore[call-arg, arg-type]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
euclidean_distances(X, Y, YY)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
euclidean_distances([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(words)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, Y, squared=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, Y, squared=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, Y, X_norm_squared=X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, Y, Y_norm_squared=Y_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, Y, X_norm_squared=1.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, Y, Y_norm_squared=1.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, Y, X_norm_squared=[[[1.0]]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, Y, Y_norm_squared=[[[1.0]]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, Y, X_norm_squared="XX")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, Y, Y_norm_squared="YY")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
euclidean_distances(X, Y, metric="l2")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# The euclidean distances for data with missing values

assert_type(nan_euclidean_distances(X), _Float2D)
assert_type(nan_euclidean_distances(X, Y), _Float2D)
assert_type(nan_euclidean_distances(X=X, Y=Y), _Float2D)
assert_type(nan_euclidean_distances(X, None), _Float2D)
assert_type(nan_euclidean_distances(X, Y, squared=False, missing_values=np.nan, copy=True), _Float2D)
assert_type(nan_euclidean_distances(X, Y).shape, tuple[int, int])
assert_type(nan_euclidean_distances(X_list, X_list), _Float2D)
assert_type(nan_euclidean_distances([[0, float("nan")], [1, 1.5]]), _Float2D)
assert_type(nan_euclidean_distances(X_f32, X_int), _Float2D)
assert_type(nan_euclidean_distances(X, squared=True), _Float2D)
assert_type(nan_euclidean_distances(X, squared=np.True_), _Float2D)
# the value that marks what is missing is a number
assert_type(nan_euclidean_distances(X, missing_values=-1), _Float2D)
assert_type(nan_euclidean_distances(X, missing_values=0.5), _Float2D)
assert_type(nan_euclidean_distances(X, missing_values=np.float32(1)), _Float2D)
assert_type(nan_euclidean_distances(X, missing_values=np.int8(1)), _Float2D)
assert_type(nan_euclidean_distances(X, copy=False), _Float2D)
assert_type(nan_euclidean_distances(X, copy=np.False_), _Float2D)

nan_euclidean_distances()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
nan_euclidean_distances(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
nan_euclidean_distances(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
nan_euclidean_distances(X, Y, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
nan_euclidean_distances([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
nan_euclidean_distances(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
nan_euclidean_distances(X, squared=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
nan_euclidean_distances(X, squared=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
nan_euclidean_distances(X, missing_values=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
nan_euclidean_distances(X, missing_values="nan")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
nan_euclidean_distances(X, copy=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
nan_euclidean_distances(X, copy=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# unlike the other distances, these do not take a sparse matrix
nan_euclidean_distances(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
nan_euclidean_distances(X, Y_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The nearest sample of `Y` for each sample of `X`: its index, and the distance to it

assert_type(pairwise_distances_argmin_min(X, Y), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X=X, Y=Y), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X, Y, axis=1, metric="euclidean", metric_kwargs=None), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X, Y)[0].shape, tuple[int])
assert_type(pairwise_distances_argmin_min(X, Y)[1].shape, tuple[int])
assert_type(pairwise_distances_argmin_min(X_list, X_list), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X_f32, X_int), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X_csr, Y_csr), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X_coo, Y), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X, Y_csr), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X_any, X_any), tuple[_Indices, _Float1D])
# with `axis=0`, the nearest sample of `X` for each sample of `Y`
assert_type(pairwise_distances_argmin_min(X, Y, axis=0), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X, Y, metric="manhattan"), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X, Y, metric=metric_name), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X, Y, metric=argmin_metric), tuple[_Indices, _Float1D])
# the names that only these two functions take
assert_type(pairwise_distances_argmin_min(X, Y, metric="infinity"), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X, Y, metric="p"), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X, Y, metric="sokalmichener"), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X, Y, metric=manhattan), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X, Y, metric=minkowski, metric_kwargs={"p": 1}), tuple[_Indices, _Float1D])
assert_type(pairwise_distances_argmin_min(X, Y, metric="minkowski", metric_kwargs={"p": 1}), tuple[_Indices, _Float1D])

pairwise_distances_argmin_min(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
pairwise_distances_argmin_min(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin_min(None, Y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin_min(X, Y, 0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
pairwise_distances_argmin_min([0.0, 1.0], Y)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin_min(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin_min(X, Y, axis=2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin_min(X, Y, axis=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin_min(X, Y, axis="1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin_min(X, Y, metric="precomputed")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin_min(X, Y, metric="nope")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin_min(X, Y, metric=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin_min(X, Y, metric=not_a_metric)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin_min(X, Y, metric_kwargs=[("p", 1)])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin_min(X, Y, metric_kwargs="p")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# unlike `pairwise_distances`, these two need numbers, also with a function
pairwise_distances_argmin_min(words, words, metric=edit_distance)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# a numpy integer is not taken as the axis, although it passes the validation
pairwise_distances_argmin_min(X, Y, axis=np.int64(0))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(pairwise_distances_argmin(X, Y), _Indices)
assert_type(pairwise_distances_argmin(X=X, Y=Y), _Indices)
assert_type(pairwise_distances_argmin(X, Y, axis=1, metric="euclidean", metric_kwargs=None), _Indices)
assert_type(pairwise_distances_argmin(X, Y).shape, tuple[int])
assert_type(pairwise_distances_argmin(X_list, X_list), _Indices)
assert_type(pairwise_distances_argmin(X_f32, X_int), _Indices)
assert_type(pairwise_distances_argmin(X_csr, Y_csr), _Indices)
assert_type(pairwise_distances_argmin(X_coo, Y), _Indices)
assert_type(pairwise_distances_argmin(X, Y_csr), _Indices)
assert_type(pairwise_distances_argmin(X_any, X_any), _Indices)
assert_type(pairwise_distances_argmin(X, Y, axis=0), _Indices)
assert_type(pairwise_distances_argmin(X, Y, metric="manhattan"), _Indices)
assert_type(pairwise_distances_argmin(X, Y, metric=metric_name), _Indices)
assert_type(pairwise_distances_argmin(X, Y, metric=argmin_metric), _Indices)
assert_type(pairwise_distances_argmin(X, Y, metric="infinity"), _Indices)
assert_type(pairwise_distances_argmin(X, Y, metric="p"), _Indices)
assert_type(pairwise_distances_argmin(X, Y, metric="sokalmichener"), _Indices)
assert_type(pairwise_distances_argmin(X, Y, metric=manhattan), _Indices)
assert_type(pairwise_distances_argmin(X, Y, metric=minkowski, metric_kwargs={"p": 1}), _Indices)
assert_type(pairwise_distances_argmin(X, Y, metric="minkowski", metric_kwargs={"p": 1}), _Indices)

pairwise_distances_argmin(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
pairwise_distances_argmin(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(None, Y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(X, Y, 0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
pairwise_distances_argmin([0.0, 1.0], Y)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(X, Y, axis=2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(X, Y, axis=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(X, Y, axis="1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(X, Y, metric="precomputed")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(X, Y, metric="nope")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(X, Y, metric=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(X, Y, metric=not_a_metric)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(X, Y, metric_kwargs=[("p", 1)])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(X, Y, metric_kwargs="p")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(words, words, metric=edit_distance)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pairwise_distances_argmin(X, Y, axis=np.int64(0))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The haversine and the manhattan distances are always `float64`.

assert_type(haversine_distances(X), _Float64_2D)
assert_type(haversine_distances(X, Y), _Float64_2D)
assert_type(haversine_distances(X=X, Y=Y), _Float64_2D)
assert_type(haversine_distances(X, None), _Float64_2D)
assert_type(haversine_distances(X_list, X_list), _Float64_2D)
assert_type(haversine_distances(X_f32, X_int), _Float64_2D)
assert_type(haversine_distances(X_csr, Y_csr), _Float64_2D)
assert_type(haversine_distances(X_coo, Y), _Float64_2D)
assert_type(haversine_distances(X, Y_csr), _Float64_2D)
assert_type(manhattan_distances(X), _Float64_2D)
assert_type(manhattan_distances(X, Y), _Float64_2D)
assert_type(manhattan_distances(X=X, Y=Y), _Float64_2D)
assert_type(manhattan_distances(X, None), _Float64_2D)
assert_type(manhattan_distances(X_list, X_list), _Float64_2D)
assert_type(manhattan_distances(X_f32, X_int), _Float64_2D)
assert_type(manhattan_distances(X_csr, Y_csr), _Float64_2D)
assert_type(manhattan_distances(X_coo, Y), _Float64_2D)
assert_type(manhattan_distances(X, Y_csr), _Float64_2D)
assert_type(cosine_distances(X), _Float2D)
assert_type(cosine_distances(X, Y), _Float2D)
assert_type(cosine_distances(X=X, Y=Y), _Float2D)
assert_type(cosine_distances(X, None), _Float2D)
assert_type(cosine_distances(X_list, X_list), _Float2D)
assert_type(cosine_distances(X_f32, X_int), _Float2D)
assert_type(cosine_distances(X_csr, Y_csr), _Float2D)
assert_type(cosine_distances(X_coo, Y), _Float2D)
assert_type(cosine_distances(X, Y_csr), _Float2D)

haversine_distances()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
haversine_distances(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
haversine_distances(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
haversine_distances([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
haversine_distances(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
haversine_distances(X, Y, "haversine")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
manhattan_distances()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
manhattan_distances(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
manhattan_distances(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
manhattan_distances([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
manhattan_distances(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
manhattan_distances(X, Y, "manhattan")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
cosine_distances()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
cosine_distances(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cosine_distances(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cosine_distances([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cosine_distances(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cosine_distances(X, Y, "cosine")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# The paired distances, between each sample of `X` and the sample of `Z` in the same row, have one dimension.

assert_type(paired_euclidean_distances(X, Z), _Float1D)
assert_type(paired_euclidean_distances(X=X, Y=Z), _Float1D)
assert_type(paired_euclidean_distances(X, Z).shape, tuple[int])
assert_type(paired_euclidean_distances(X_list, X_list), _Float1D)
assert_type(paired_euclidean_distances(X_f32, X_int), _Float1D)
assert_type(paired_euclidean_distances(X_csr, Z_csr), _Float1D)
assert_type(paired_euclidean_distances(X_coo, Z), _Float1D)
assert_type(paired_euclidean_distances(X, Z_csr), _Float1D)
assert_type(paired_manhattan_distances(X, Z), _Float1D)
assert_type(paired_manhattan_distances(X=X, Y=Z), _Float1D)
assert_type(paired_manhattan_distances(X, Z).shape, tuple[int])
assert_type(paired_manhattan_distances(X_list, X_list), _Float1D)
assert_type(paired_manhattan_distances(X_f32, X_int), _Float1D)
assert_type(paired_manhattan_distances(X_csr, Z_csr), _Float1D)
assert_type(paired_manhattan_distances(X_coo, Z), _Float1D)
# NOTE: scikit-learn returns a `numpy.matrix` of shape `(n_samples, 1)` for a sparse matrix with an array
assert_type(paired_manhattan_distances(X, Z_csr), _Float1D)
assert_type(paired_cosine_distances(X, Z), _Float1D)
assert_type(paired_cosine_distances(X=X, Y=Z), _Float1D)
assert_type(paired_cosine_distances(X, Z).shape, tuple[int])
assert_type(paired_cosine_distances(X_list, X_list), _Float1D)
assert_type(paired_cosine_distances(X_f32, X_int), _Float1D)
assert_type(paired_cosine_distances(X_csr, Z_csr), _Float1D)
assert_type(paired_cosine_distances(X_coo, Z), _Float1D)
assert_type(paired_cosine_distances(X, Z_csr), _Float1D)

paired_euclidean_distances(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
paired_euclidean_distances(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_euclidean_distances(None, Z)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_euclidean_distances([0.0, 1.0], Z)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_euclidean_distances(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_euclidean_distances(X, Z, "euclidean")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
paired_manhattan_distances(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
paired_manhattan_distances(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_manhattan_distances(None, Z)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_manhattan_distances([0.0, 1.0], Z)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_manhattan_distances(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_manhattan_distances(X, Z, "manhattan")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
paired_cosine_distances(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
paired_cosine_distances(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_cosine_distances(None, Z)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_cosine_distances([0.0, 1.0], Z)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_cosine_distances(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_cosine_distances(X, Z, "cosine")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

# the same by the name of the metric, or with a function
assert_type(paired_distances(X, Z), _Float1D)
assert_type(paired_distances(X=X, Y=Z, metric="euclidean"), _Float1D)
assert_type(paired_distances(X, Z).shape, tuple[int])
assert_type(paired_distances(X_list, X_list), _Float1D)
assert_type(paired_distances(X_f32, X_int), _Float1D)
assert_type(paired_distances(X, Z, metric="cosine"), _Float1D)
assert_type(paired_distances(X, Z, metric="l2"), _Float1D)
assert_type(paired_distances(X, Z, metric="l1"), _Float1D)
assert_type(paired_distances(X, Z, metric="manhattan"), _Float1D)
assert_type(paired_distances(X, Z, metric="cityblock"), _Float1D)
assert_type(paired_distances(X, Z, metric=paired_metric), _Float1D)
assert_type(paired_distances(X, Z, metric=manhattan), _Float1D)
assert_type(paired_distances(X, Z, metric=minkowski), _Float1D)
# the other keywords are not used
assert_type(paired_distances(X, Z, metric="l1", p=1), _Float1D)

paired_distances(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
paired_distances(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_distances(None, Z)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_distances(X, Z, "euclidean")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
paired_distances([0.0, 1.0], Z)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_distances(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_distances(X, Z, metric="chebyshev")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_distances(X, Z, metric="precomputed")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_distances(X, Z, metric=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_distances(X, Z, metric=not_a_metric)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_distances(words, words, metric=edit_distance)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# unlike the three functions above, this one does not take a sparse matrix
paired_distances(X_csr, Z)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
paired_distances(X, Z_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The linear kernel and the cosine similarity are an array of floats with two dimensions.

assert_type(linear_kernel(X), _Float2D)
assert_type(linear_kernel(X, Y), _Float2D)
assert_type(linear_kernel(X, Y, True), _Float2D)
assert_type(linear_kernel(X=X, Y=Y, dense_output=True), _Float2D)
assert_type(linear_kernel(X, None), _Float2D)
assert_type(linear_kernel(X, Y).shape, tuple[int, int])
assert_type(linear_kernel(X_list, X_list), _Float2D)
assert_type(linear_kernel(X_f32, X_int), _Float2D)
assert_type(linear_kernel(X_csr, Y_csr), _Float2D)
assert_type(linear_kernel(X_coo, Y), _Float2D)
assert_type(linear_kernel(X, Y_csr), _Float2D)
assert_type(linear_kernel(X_any, X_any), _Float2D)
assert_type(linear_kernel(X_unknown, X_unknown), _Float2D)
assert_type(linear_kernel(X_csr_unknown, X_csr_unknown), _Float2D)
assert_type(linear_kernel(X_csr, dense_output=True), _Float2D)
assert_type(linear_kernel(X_csr, Y_csr, True), _Float2D)
assert_type(linear_kernel(X_csr, None), _Float2D)
assert_type(linear_kernel(X_coo, Y_csr), _Float2D)
# they are sparse with `dense_output=False`, if `X` and `Y` are both sparse
assert_type(linear_kernel(X_csr, dense_output=False), _CSR)
assert_type(linear_kernel(X_csr, None, False), _CSR)
assert_type(linear_kernel(X_csr, Y_csr, False), _CSR)
assert_type(linear_kernel(X_coo, Y_csr, dense_output=False), _CSR)
assert_type(linear_kernel(X_coo, dense_output=False), _CSR)
assert_type(linear_kernel(X_coo, Y_csr, False), _CSR)
assert_type(linear_kernel(X_csr, None, dense_output=False), _CSR)
assert_type(linear_kernel(X=X_csr, Y=Y_csr, dense_output=False), _CSR)
assert_type(linear_kernel(X_csr_unknown, X_csr_unknown, dense_output=False), _CSR)
# and still an array if one of them is an array
assert_type(linear_kernel(X, dense_output=False), _Float2D)
assert_type(linear_kernel(X, Y_csr, False), _Float2D)
assert_type(linear_kernel(X_csr, Y, dense_output=False), _Float2D)
assert_type(linear_kernel(X_csr, Y, False), _Float2D)
assert_type(linear_kernel(X_csr, Y, np.True_), _Float2D)
assert_type(linear_kernel(X_unknown, dense_output=False), _Float2D)
assert_type(linear_kernel(X, dense_output=flag), _Float2D)
assert_type(linear_kernel(X, dense_output=np.True_), _Float2D)
# an array or a sparse matrix for the calls that can give both
assert_type(linear_kernel(X_any, dense_output=False), _Float2D | _CSR)
assert_type(linear_kernel(X_any, X_any, False), _Float2D | _CSR)
assert_type(linear_kernel(X_csr, X_any, False), _Float2D | _CSR)
assert_type(linear_kernel(X_csr, dense_output=flag), _Float2D | _CSR)
assert_type(linear_kernel(X_csr, Y_csr, flag), _Float2D | _CSR)
assert_type(linear_kernel(X_csr, None, flag), _Float2D | _CSR)
assert_type(linear_kernel(X_csr, Y_csr, np.False_), _Float2D | _CSR)
assert_type(linear_kernel(X_csr, dense_output=np.False_), _Float2D | _CSR)
assert_type(linear_kernel(X_coo, Y_csr, flag), _Float2D | _CSR)
assert_type(linear_kernel(X_coo, dense_output=flag), _Float2D | _CSR)
assert_type(linear_kernel(X_csr, None, dense_output=flag), _Float2D | _CSR)
# the same with a numpy `bool`, which a type-checker cannot split into `True` and `False`
assert_type(linear_kernel(X_coo, Y_csr, np.True_), _Float2D | _CSR)
assert_type(linear_kernel(X_csr, None, np.False_), _Float2D | _CSR)
assert_type(linear_kernel(X_coo, dense_output=np.False_), _Float2D | _CSR)
assert_type(linear_kernel(X_any, X_any, flag), _Float2D | _CSR)

linear_kernel()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
linear_kernel(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
linear_kernel(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
linear_kernel([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
linear_kernel(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
linear_kernel(X, Y, True, 1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
linear_kernel(X, dense_output=0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
linear_kernel(X, dense_output=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
linear_kernel(X_csr, dense_output="False")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

assert_type(cosine_similarity(X), _Float2D)
assert_type(cosine_similarity(X, Y), _Float2D)
assert_type(cosine_similarity(X, Y, True), _Float2D)
assert_type(cosine_similarity(X=X, Y=Y, dense_output=True), _Float2D)
assert_type(cosine_similarity(X, None), _Float2D)
assert_type(cosine_similarity(X, Y).shape, tuple[int, int])
assert_type(cosine_similarity(X_list, X_list), _Float2D)
assert_type(cosine_similarity(X_f32, X_int), _Float2D)
assert_type(cosine_similarity(X_csr, Y_csr), _Float2D)
assert_type(cosine_similarity(X_coo, Y), _Float2D)
assert_type(cosine_similarity(X, Y_csr), _Float2D)
assert_type(cosine_similarity(X_any, X_any), _Float2D)
assert_type(cosine_similarity(X_unknown, X_unknown), _Float2D)
assert_type(cosine_similarity(X_csr_unknown, X_csr_unknown), _Float2D)
assert_type(cosine_similarity(X_csr, dense_output=True), _Float2D)
assert_type(cosine_similarity(X_csr, Y_csr, True), _Float2D)
assert_type(cosine_similarity(X_csr, None), _Float2D)
assert_type(cosine_similarity(X_coo, Y_csr), _Float2D)
assert_type(cosine_similarity(X_csr, dense_output=False), _CSR)
assert_type(cosine_similarity(X_csr, None, False), _CSR)
assert_type(cosine_similarity(X_csr, Y_csr, False), _CSR)
assert_type(cosine_similarity(X_coo, Y_csr, dense_output=False), _CSR)
assert_type(cosine_similarity(X_coo, dense_output=False), _CSR)
assert_type(cosine_similarity(X_coo, Y_csr, False), _CSR)
assert_type(cosine_similarity(X_csr, None, dense_output=False), _CSR)
assert_type(cosine_similarity(X=X_csr, Y=Y_csr, dense_output=False), _CSR)
assert_type(cosine_similarity(X_csr_unknown, X_csr_unknown, dense_output=False), _CSR)
assert_type(cosine_similarity(X, dense_output=False), _Float2D)
assert_type(cosine_similarity(X, Y_csr, False), _Float2D)
assert_type(cosine_similarity(X_csr, Y, dense_output=False), _Float2D)
assert_type(cosine_similarity(X_csr, Y, False), _Float2D)
assert_type(cosine_similarity(X_csr, Y, np.True_), _Float2D)
assert_type(cosine_similarity(X_unknown, dense_output=False), _Float2D)
assert_type(cosine_similarity(X, dense_output=flag), _Float2D)
assert_type(cosine_similarity(X, dense_output=np.True_), _Float2D)
assert_type(cosine_similarity(X_any, dense_output=False), _Float2D | _CSR)
assert_type(cosine_similarity(X_any, X_any, False), _Float2D | _CSR)
assert_type(cosine_similarity(X_csr, X_any, False), _Float2D | _CSR)
assert_type(cosine_similarity(X_csr, dense_output=flag), _Float2D | _CSR)
assert_type(cosine_similarity(X_csr, Y_csr, flag), _Float2D | _CSR)
assert_type(cosine_similarity(X_csr, None, flag), _Float2D | _CSR)
assert_type(cosine_similarity(X_csr, Y_csr, np.False_), _Float2D | _CSR)
assert_type(cosine_similarity(X_csr, dense_output=np.False_), _Float2D | _CSR)
assert_type(cosine_similarity(X_coo, Y_csr, flag), _Float2D | _CSR)
assert_type(cosine_similarity(X_coo, dense_output=flag), _Float2D | _CSR)
assert_type(cosine_similarity(X_csr, None, dense_output=flag), _Float2D | _CSR)
# the same with a numpy `bool`, which a type-checker cannot split into `True` and `False`
assert_type(cosine_similarity(X_coo, Y_csr, np.True_), _Float2D | _CSR)
assert_type(cosine_similarity(X_csr, None, np.False_), _Float2D | _CSR)
assert_type(cosine_similarity(X_coo, dense_output=np.False_), _Float2D | _CSR)
assert_type(cosine_similarity(X_any, X_any, flag), _Float2D | _CSR)

cosine_similarity()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
cosine_similarity(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
cosine_similarity(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
cosine_similarity([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
cosine_similarity(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
cosine_similarity(X, Y, True, 1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
cosine_similarity(X, dense_output=0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
cosine_similarity(X, dense_output=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
cosine_similarity(X_csr, dense_output="False")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The other kernels are an array as well. Their parameters are numbers.

assert_type(polynomial_kernel(X), _Float2D)
assert_type(polynomial_kernel(X, Y), _Float2D)
assert_type(polynomial_kernel(X, Y, 2, 0.5, 0), _Float2D)
assert_type(polynomial_kernel(X=X, Y=Y, degree=3, gamma=None, coef0=1), _Float2D)
assert_type(polynomial_kernel(X, None), _Float2D)
assert_type(polynomial_kernel(X, Y).shape, tuple[int, int])
assert_type(polynomial_kernel(X_list, X_list), _Float2D)
assert_type(polynomial_kernel(X_f32, X_int), _Float2D)
assert_type(polynomial_kernel(X_csr, Y_csr), _Float2D)
assert_type(polynomial_kernel(X_coo, Y), _Float2D)
assert_type(polynomial_kernel(X, Y_csr), _Float2D)
assert_type(polynomial_kernel(X, degree=2.5, gamma=1, coef0=-1.5), _Float2D)
assert_type(polynomial_kernel(X, degree=np.int64(2), gamma=np.float32(0.5), coef0=np.float64(1)), _Float2D)
assert_type(polynomial_kernel(X, degree=np.float64(2), gamma=np.int64(1), coef0=np.int64(1)), _Float2D)
assert_type(sigmoid_kernel(X), _Float2D)
assert_type(sigmoid_kernel(X, Y), _Float2D)
assert_type(sigmoid_kernel(X, Y, 0.5, 0), _Float2D)
assert_type(sigmoid_kernel(X=X, Y=Y, gamma=None, coef0=1), _Float2D)
assert_type(sigmoid_kernel(X, None), _Float2D)
assert_type(sigmoid_kernel(X, Y).shape, tuple[int, int])
assert_type(sigmoid_kernel(X_list, X_list), _Float2D)
assert_type(sigmoid_kernel(X_f32, X_int), _Float2D)
assert_type(sigmoid_kernel(X_csr, Y_csr), _Float2D)
assert_type(sigmoid_kernel(X_coo, Y), _Float2D)
assert_type(sigmoid_kernel(X, Y_csr), _Float2D)
assert_type(sigmoid_kernel(X, gamma=1, coef0=-1.5), _Float2D)
assert_type(sigmoid_kernel(X, gamma=np.float32(0.5), coef0=np.float64(1)), _Float2D)
assert_type(sigmoid_kernel(X, gamma=np.int64(1), coef0=np.int64(1)), _Float2D)
assert_type(rbf_kernel(X), _Float2D)
assert_type(rbf_kernel(X, Y), _Float2D)
assert_type(rbf_kernel(X, Y, 0.5), _Float2D)
assert_type(rbf_kernel(X=X, Y=Y, gamma=None), _Float2D)
assert_type(rbf_kernel(X, None), _Float2D)
assert_type(rbf_kernel(X, Y).shape, tuple[int, int])
assert_type(rbf_kernel(X_list, X_list), _Float2D)
assert_type(rbf_kernel(X_f32, X_int), _Float2D)
assert_type(rbf_kernel(X_csr, Y_csr), _Float2D)
assert_type(rbf_kernel(X_coo, Y), _Float2D)
assert_type(rbf_kernel(X, Y_csr), _Float2D)
assert_type(rbf_kernel(X, gamma=1), _Float2D)
assert_type(rbf_kernel(X, gamma=np.float32(0.5)), _Float2D)
assert_type(rbf_kernel(X, gamma=np.int64(1)), _Float2D)
# the laplacian kernel is always `float64`
assert_type(laplacian_kernel(X), _Float64_2D)
assert_type(laplacian_kernel(X, Y), _Float64_2D)
assert_type(laplacian_kernel(X, Y, 0.5), _Float64_2D)
assert_type(laplacian_kernel(X=X, Y=Y, gamma=None), _Float64_2D)
assert_type(laplacian_kernel(X, None), _Float64_2D)
assert_type(laplacian_kernel(X_list, X_list), _Float64_2D)
assert_type(laplacian_kernel(X_f32, X_int), _Float64_2D)
assert_type(laplacian_kernel(X_csr, Y_csr), _Float64_2D)
assert_type(laplacian_kernel(X_coo, Y), _Float64_2D)
assert_type(laplacian_kernel(X, Y_csr), _Float64_2D)
assert_type(laplacian_kernel(X, gamma=1), _Float64_2D)
assert_type(laplacian_kernel(X, gamma=np.float32(0.5)), _Float64_2D)
assert_type(laplacian_kernel(X, gamma=np.int64(1)), _Float64_2D)

polynomial_kernel()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
polynomial_kernel(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
polynomial_kernel(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
polynomial_kernel([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
polynomial_kernel(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
polynomial_kernel(X, Y, 3, None, 1, None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
polynomial_kernel(X, degree=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
polynomial_kernel(X, degree="3")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
polynomial_kernel(X, gamma="scale")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
polynomial_kernel(X, gamma=[0.5])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
polynomial_kernel(X, coef0=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
polynomial_kernel(X, coef0="1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sigmoid_kernel()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
sigmoid_kernel(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sigmoid_kernel(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sigmoid_kernel([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sigmoid_kernel(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sigmoid_kernel(X, Y, None, 1, None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
sigmoid_kernel(X, gamma="scale")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sigmoid_kernel(X, gamma=[0.5])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sigmoid_kernel(X, coef0=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sigmoid_kernel(X, coef0="1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sigmoid_kernel(X, degree=3)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
rbf_kernel()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
rbf_kernel(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
rbf_kernel(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
rbf_kernel([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
rbf_kernel(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
rbf_kernel(X, Y, None, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
rbf_kernel(X, gamma="scale")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
rbf_kernel(X, gamma=[0.5])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
rbf_kernel(X, coef0=1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
laplacian_kernel()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
laplacian_kernel(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
laplacian_kernel(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
laplacian_kernel([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
laplacian_kernel(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
laplacian_kernel(X, Y, None, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
laplacian_kernel(X, gamma="scale")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
laplacian_kernel(X, gamma=[0.5])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
laplacian_kernel(X, coef0=1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

# the two chi-squared kernels
assert_type(additive_chi2_kernel(X), _Float2D)
assert_type(additive_chi2_kernel(X, Y), _Float2D)
assert_type(additive_chi2_kernel(X=X, Y=Y), _Float2D)
assert_type(additive_chi2_kernel(X, None), _Float2D)
assert_type(additive_chi2_kernel(X, Y).shape, tuple[int, int])
assert_type(additive_chi2_kernel(X_list, X_list), _Float2D)
assert_type(additive_chi2_kernel(X_f32, X_int), _Float2D)
assert_type(chi2_kernel(X), _Float2D)
assert_type(chi2_kernel(X, Y), _Float2D)
assert_type(chi2_kernel(X, Y, 0.5), _Float2D)
assert_type(chi2_kernel(X=X, Y=Y, gamma=1.0), _Float2D)
assert_type(chi2_kernel(X, None), _Float2D)
assert_type(chi2_kernel(X, Y).shape, tuple[int, int])
assert_type(chi2_kernel(X_list, X_list), _Float2D)
assert_type(chi2_kernel(X_f32, X_int), _Float2D)
assert_type(chi2_kernel(X, gamma=2), _Float2D)
assert_type(chi2_kernel(X, gamma=np.float32(0.5)), _Float2D)
assert_type(chi2_kernel(X, gamma=np.int64(1)), _Float2D)

additive_chi2_kernel()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
additive_chi2_kernel(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
additive_chi2_kernel(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
additive_chi2_kernel([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
additive_chi2_kernel(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
additive_chi2_kernel(X, Y, 1.0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
chi2_kernel()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
chi2_kernel(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
chi2_kernel(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
chi2_kernel([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
chi2_kernel(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
chi2_kernel(X, Y, 1.0, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
chi2_kernel(X, gamma="scale")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
chi2_kernel(X, gamma=[0.5])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# unlike the other kernels, these two do not take a sparse matrix, and `gamma` cannot be `None`
additive_chi2_kernel(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
additive_chi2_kernel(X, Y_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
chi2_kernel(X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
chi2_kernel(X, Y_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
chi2_kernel(X, gamma=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The distances by the name of the metric are an array of floats with two dimensions.

assert_type(pairwise_distances(X), _Float2D)
assert_type(pairwise_distances(X, Y), _Float2D)
assert_type(pairwise_distances(X, Y, "manhattan"), _Float2D)
assert_type(pairwise_distances(X=X, Y=Y, metric="euclidean"), _Float2D)
assert_type(pairwise_distances(X, None, "euclidean", n_jobs=None, ensure_all_finite=True), _Float2D)
assert_type(pairwise_distances(X, Y).shape, tuple[int, int])
assert_type(pairwise_distances(X_list, X_list), _Float2D)
assert_type(pairwise_distances([[0, 1], [1, 1.5]], [[1, 0]]), _Float2D)
assert_type(pairwise_distances(X_f32, X_int), _Float2D)
assert_type(pairwise_distances(X_csr, Y_csr), _Float2D)
assert_type(pairwise_distances(X_coo, Y), _Float2D)
assert_type(pairwise_distances(X, Y_csr), _Float2D)
assert_type(pairwise_distances(X_any, X_any), _Float2D)
assert_type(pairwise_distances(X_csr, Y_csr, "manhattan"), _Float2D)
assert_type(pairwise_distances(X_any, metric="manhattan"), _Float2D)
# also for data of an unknown dtype
assert_type(pairwise_distances(X_unknown), _Float2D)
assert_type(pairwise_distances(X_unknown, X_unknown, "manhattan"), _Float2D)
assert_type(pairwise_distances(X_csr_unknown), _Float2D)
assert_type(pairwise_distances(X_csr_unknown, metric="manhattan"), _Float2D)
# sparse features with each option
assert_type(pairwise_distances(X_csr, None, "manhattan", n_jobs=np.int64(1), ensure_all_finite=np.True_), _Float2D)
assert_type(pairwise_distances(X_csr, Y_csr, "euclidean", n_jobs=None, ensure_all_finite="allow-nan", squared=True), _Float2D)
# the metrics of scikit-learn
assert_type(pairwise_distances(X, metric="euclidean"), _Float2D)
assert_type(pairwise_distances(X, metric="l2"), _Float2D)
assert_type(pairwise_distances(X, metric="l1"), _Float2D)
assert_type(pairwise_distances(X, metric="manhattan"), _Float2D)
assert_type(pairwise_distances(X, metric="cityblock"), _Float2D)
assert_type(pairwise_distances(X, metric="cosine"), _Float2D)
assert_type(pairwise_distances(X, metric="nan_euclidean"), _Float2D)
assert_type(pairwise_distances(X, metric="haversine"), _Float2D)
# the metrics of scipy
assert_type(pairwise_distances(X, metric="braycurtis"), _Float2D)
assert_type(pairwise_distances(X, metric="canberra"), _Float2D)
assert_type(pairwise_distances(X, metric="chebyshev"), _Float2D)
assert_type(pairwise_distances(X, metric="correlation"), _Float2D)
assert_type(pairwise_distances(X, metric="dice"), _Float2D)
assert_type(pairwise_distances(X, metric="hamming"), _Float2D)
assert_type(pairwise_distances(X, metric="jaccard"), _Float2D)
assert_type(pairwise_distances(X, metric="mahalanobis"), _Float2D)
assert_type(pairwise_distances(X, metric="minkowski"), _Float2D)
assert_type(pairwise_distances(X, metric="rogerstanimoto"), _Float2D)
assert_type(pairwise_distances(X, metric="russellrao"), _Float2D)
assert_type(pairwise_distances(X, metric="seuclidean"), _Float2D)
assert_type(pairwise_distances(X, metric="sokalsneath"), _Float2D)
assert_type(pairwise_distances(X, metric="sqeuclidean"), _Float2D)
assert_type(pairwise_distances(X, metric="yule"), _Float2D)
# scikit-learn still lists this one, but scipy does not have it anymore
assert_type(pairwise_distances(X, metric="wminkowski"), _Float2D)
# a known limit: sparse data is accepted with each name, but the metrics of scipy and "nan_euclidean" raise for it
assert_type(pairwise_distances(X_csr, metric="minkowski"), _Float2D)
assert_type(pairwise_distances(X, metric=metric_name), _Float2D)
assert_type(pairwise_distances(X_csr, metric=metric_name), _Float2D)
# the other keywords are passed to the metric
assert_type(pairwise_distances(X, metric="minkowski", p=1), _Float2D)
assert_type(pairwise_distances(X, Y, "minkowski", p=1), _Float2D)
assert_type(pairwise_distances(X, n_jobs=2), _Float2D)
assert_type(pairwise_distances(X, n_jobs=np.int64(1)), _Float2D)
assert_type(pairwise_distances(X, ensure_all_finite=False), _Float2D)
assert_type(pairwise_distances(X, ensure_all_finite="allow-nan"), _Float2D)
assert_type(pairwise_distances(X, ensure_all_finite=np.True_), _Float2D)

# with "precomputed", the data are the distances, which are returned: a sparse matrix in the CSR format
assert_type(pairwise_distances(D, metric="precomputed"), _Float2D)
assert_type(pairwise_distances(D, None, "precomputed"), _Float2D)
assert_type(pairwise_distances(D_list, metric="precomputed"), _Float2D)
assert_type(pairwise_distances(D_f32, metric="precomputed"), _Float2D)
assert_type(pairwise_distances(D, metric=metric), _Float2D)
assert_type(pairwise_distances(D, None, metric, n_jobs=1, ensure_all_finite=False), _Float2D)
assert_type(pairwise_distances(D_unknown, metric="precomputed"), _Float2D)
assert_type(pairwise_distances(D_unknown, D_unknown, "precomputed"), _Float2D)
assert_type(pairwise_distances(D, metric="precomputed", n_jobs=np.int64(1), ensure_all_finite=np.True_), _Float2D)
assert_type(pairwise_distances(D, D_csr, "precomputed", n_jobs=None, ensure_all_finite="allow-nan", p=1), _Float2D)
assert_type(pairwise_distances(D_csr, metric="precomputed"), _CSR)
assert_type(pairwise_distances(D_csr, None, "precomputed"), _CSR)
assert_type(pairwise_distances(D_csr, D, "precomputed"), _CSR)
assert_type(pairwise_distances(D_coo, metric="precomputed"), _CSR)
assert_type(pairwise_distances(X=D_csr, Y=D_csr, metric="precomputed"), _CSR)
assert_type(pairwise_distances(D_csr, None, "precomputed", n_jobs=1, ensure_all_finite=False), _CSR)
assert_type(pairwise_distances(D_csr, metric="precomputed", n_jobs=np.int64(1), ensure_all_finite="allow-nan"), _CSR)
assert_type(pairwise_distances(D_csr_unknown, metric="precomputed"), _CSR)
assert_type(pairwise_distances(D_coo, None, "precomputed"), _CSR)
assert_type(pairwise_distances(D_csr, D_csr, "precomputed"), _CSR)
assert_type(pairwise_distances(D_csr, D, metric="precomputed"), _CSR)
assert_type(pairwise_distances(D_csr, None, metric="precomputed"), _CSR)
assert_type(pairwise_distances(D_csr, None, "precomputed", n_jobs=np.int64(1), ensure_all_finite=np.True_), _CSR)
assert_type(pairwise_distances(D_csr, D, "precomputed", n_jobs=None, ensure_all_finite="allow-nan", p=1), _CSR)
assert_type(pairwise_distances(D_csr, metric="precomputed", n_jobs=None, ensure_all_finite=np.True_, p=1), _CSR)
# an array or a sparse matrix for the calls that can give both
assert_type(pairwise_distances(D_any, metric="precomputed"), _Float2D | _CSR)
assert_type(pairwise_distances(D_any, None, "precomputed"), _Float2D | _CSR)
assert_type(pairwise_distances(D_csr, metric=metric), _Float2D | _CSR)
assert_type(pairwise_distances(D_any, D_any, "precomputed", n_jobs=1, ensure_all_finite=np.False_), _Float2D | _CSR)

# with a function, the samples can be of any kind
assert_type(pairwise_distances(X, metric=manhattan), _Float2D)
assert_type(pairwise_distances(X, Y, manhattan), _Float2D)
assert_type(pairwise_distances(X_csr, metric=minkowski, p=1), _Float2D)
assert_type(pairwise_distances(X, metric=minkowski, p=1), _Float2D)
assert_type(pairwise_distances(X, metric=untyped), _Float2D)
assert_type(pairwise_distances(X_unknown, metric=untyped), _Float2D)
assert_type(pairwise_distances(words, metric=edit_distance), _Float2D)
assert_type(pairwise_distances(words, None, edit_distance), _Float2D)
assert_type(pairwise_distances(words, None, metric=edit_distance), _Float2D)
assert_type(pairwise_distances(words, words, edit_distance), _Float2D)
assert_type(pairwise_distances(words_array, words_array, metric=edit_distance), _Float2D)
assert_type(pairwise_distances(X=words, Y=words_array, metric=edit_distance), _Float2D)
assert_type(pairwise_distances(words, None, edit_distance, n_jobs=1, ensure_all_finite=False), _Float2D)
assert_type(pairwise_distances(words, metric=edit_distance, n_jobs=np.int64(1), ensure_all_finite="allow-nan"), _Float2D)
assert_type(pairwise_distances(words, metric=edit_distance, n_jobs=None, ensure_all_finite=np.True_), _Float2D)
assert_type(pairwise_distances(words, None, edit_distance, n_jobs=np.int64(1), ensure_all_finite=np.True_), _Float2D)
assert_type(pairwise_distances(words, words, edit_distance, n_jobs=None, ensure_all_finite="allow-nan"), _Float2D)
# also numbers in one dimension
assert_type(pairwise_distances([0.0, 1.0, 3.0], metric=minkowski, p=1), _Float2D)
assert_type(pairwise_distances([0.0, 1.0, 3.0], None, minkowski, p=1), _Float2D)
# the function can have parameters of its own
assert_type(pairwise_distances(X, metric=weighted, w=2.0), _Float2D)

pairwise_distances()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(X, Y, "euclidean", None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
pairwise_distances([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(X, metric="nope")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(X, metric=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(X, metric=not_a_metric)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(X, n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(X, n_jobs="1")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(X, ensure_all_finite="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(X, ensure_all_finite=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(D_csr, metric="precomputed", n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(D_csr, None, "precomputed", ensure_all_finite="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(D_csr, "Y", "precomputed")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(D_csr, None, "precomputed", 1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(D_csr, None, "precomputed", n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(D_csr, metric="precomputed", ensure_all_finite="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the names that only `pairwise_distances_argmin` and `pairwise_distances_argmin_min` take
pairwise_distances(X, metric="infinity")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(X, metric="p")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(X, metric="sokalmichener")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# samples that are not numbers need a function
pairwise_distances(words)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(words, metric="euclidean")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(words, metric="precomputed")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(X, words)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(None, metric=edit_distance)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(words, 1.5, edit_distance)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(words, 1.5, metric=edit_distance)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(None, None, edit_distance)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(words, None, "euclidean")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(words, None, edit_distance, 1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(words, metric=edit_distance, n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(words, None, edit_distance, ensure_all_finite="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(words, None, edit_distance, n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances(words, metric=edit_distance, ensure_all_finite="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The same distances as a generator of chunks, which are some rows of the distance matrix each

assert_type(pairwise_distances_chunked(X), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X, Y), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X=X, Y=Y, metric="euclidean"), Generator[_Float2D])
assert_type(
    pairwise_distances_chunked(X, None, reduce_func=None, metric="euclidean", n_jobs=None, working_memory=None),
    Generator[_Float2D],
)
assert_type(next(pairwise_distances_chunked(X)), _Float2D)
assert_type(pairwise_distances_chunked(X_list, X_list), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X_f32, X_int), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X_csr, Y_csr), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X_coo, Y), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X, Y_csr), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X_any, X_any), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X, metric="manhattan"), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X_csr, metric="manhattan"), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X, metric=metric_name), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X_any, metric=metric_name), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X_unknown), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X_unknown, X_unknown, metric="manhattan"), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X_csr_unknown), Generator[_Float2D])
# sparse features with each option
assert_type(
    pairwise_distances_chunked(
        X_csr, None, reduce_func=None, metric="manhattan", n_jobs=np.int64(1), working_memory=np.float32(1)
    ),
    Generator[_Float2D],
)
assert_type(
    pairwise_distances_chunked(X_csr, Y_csr, metric="euclidean", n_jobs=None, working_memory=None, squared=True),
    Generator[_Float2D],
)
assert_type(pairwise_distances_chunked(X, metric="minkowski", p=1), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X, n_jobs=2, working_memory=64), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X, n_jobs=np.int64(1), working_memory=0.5), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X, working_memory=np.float32(1)), Generator[_Float2D])
# the chunks of precomputed distances
assert_type(pairwise_distances_chunked(D, metric="precomputed"), Generator[_Float2D])
assert_type(pairwise_distances_chunked(D_list, metric="precomputed"), Generator[_Float2D])
assert_type(pairwise_distances_chunked(D, metric=metric), Generator[_Float2D])
assert_type(pairwise_distances_chunked(D_unknown, metric="precomputed"), Generator[_Float2D])
assert_type(pairwise_distances_chunked(D, D, metric="precomputed"), Generator[_Float2D])
assert_type(pairwise_distances_chunked(D, D_csr, metric="precomputed"), Generator[_Float2D])
assert_type(
    pairwise_distances_chunked(D, metric="precomputed", n_jobs=np.int64(1), working_memory=np.float32(1)), Generator[_Float2D]
)
assert_type(
    pairwise_distances_chunked(D, None, reduce_func=None, metric="precomputed", n_jobs=None, working_memory=None, p=1),
    Generator[_Float2D],
)
assert_type(pairwise_distances_chunked(D, None, reduce_func=None, metric=metric, n_jobs=1, working_memory=1), Generator[_Float2D])
assert_type(pairwise_distances_chunked(D_csr, metric="precomputed"), Generator[_CSR])
assert_type(pairwise_distances_chunked(D_coo, metric="precomputed"), Generator[_CSR])
assert_type(next(pairwise_distances_chunked(D_csr, metric="precomputed")), _CSR)
assert_type(pairwise_distances_chunked(D_csr_unknown, metric="precomputed"), Generator[_CSR])
assert_type(pairwise_distances_chunked(D_csr, D, metric="precomputed"), Generator[_CSR])
assert_type(pairwise_distances_chunked(D_csr, D_csr, metric="precomputed"), Generator[_CSR])
assert_type(
    pairwise_distances_chunked(D_csr, metric="precomputed", n_jobs=np.int64(1), working_memory=np.float32(1)), Generator[_CSR]
)
assert_type(
    pairwise_distances_chunked(D_csr, None, reduce_func=None, metric="precomputed", n_jobs=None, working_memory=None, p=1),
    Generator[_CSR],
)
assert_type(
    pairwise_distances_chunked(D_csr, None, reduce_func=None, metric="precomputed", n_jobs=1, working_memory=1), Generator[_CSR]
)
# a generator of arrays or one of sparse matrices for the calls that can give both
assert_type(pairwise_distances_chunked(D_any, metric="precomputed"), Generator[_Float2D] | Generator[_CSR])
assert_type(pairwise_distances_chunked(D_csr, metric=metric), Generator[_Float2D] | Generator[_CSR])
assert_type(
    pairwise_distances_chunked(D_any, D_any, reduce_func=None, metric="precomputed", n_jobs=1, working_memory=1),
    Generator[_Float2D] | Generator[_CSR],
)
# with a function, the samples can be of any kind
assert_type(pairwise_distances_chunked(X, metric=manhattan), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X_csr, metric=minkowski, p=1), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X, metric=untyped), Generator[_Float2D])
assert_type(pairwise_distances_chunked(X_unknown, metric=untyped), Generator[_Float2D])
assert_type(pairwise_distances_chunked(words, metric=edit_distance), Generator[_Float2D])
assert_type(pairwise_distances_chunked(words, words_array, metric=edit_distance), Generator[_Float2D])
assert_type(
    pairwise_distances_chunked(words, metric=edit_distance, n_jobs=np.int64(1), working_memory=np.float32(1)), Generator[_Float2D]
)
assert_type(
    pairwise_distances_chunked(words_array, None, reduce_func=None, metric=edit_distance, n_jobs=None, working_memory=None),
    Generator[_Float2D],
)
assert_type(pairwise_distances_chunked([0.0, 1.0, 3.0], metric=minkowski, p=1), Generator[_Float2D])
assert_type(
    pairwise_distances_chunked(words_array, None, reduce_func=None, metric=edit_distance, n_jobs=1, working_memory=1),
    Generator[_Float2D],
)

# functions that reduce a chunk of the distance matrix: to an array, to a tuple, to nothing, to a list and to a matrix
row_sums: Callable[[onp.Array2D[np.float64], int], onp.Array1D[np.float64]]
neighbors: Callable[[onp.Array2D[np.float64], int], tuple[list[onp.Array1D[np.intp]], onp.Array1D[np.float64]]]
in_place: Callable[[onp.Array2D[np.float64], int], None]
to_list: Callable[..., list[float]]
to_sparse: Callable[[Any, int], sp.csr_matrix[np.float64]]
to_number: Callable[[onp.Array2D[np.float64], int], float]
no_start: Callable[[onp.Array2D[np.float64]], onp.Array1D[np.float64]]

# the generator then gives what the function returns
assert_type(pairwise_distances_chunked(X, reduce_func=row_sums), Generator[onp.Array1D[np.float64]])
assert_type(next(pairwise_distances_chunked(X, reduce_func=row_sums)), onp.Array1D[np.float64])
assert_type(
    pairwise_distances_chunked(X, reduce_func=neighbors), Generator[tuple[list[onp.Array1D[np.intp]], onp.Array1D[np.float64]]]
)
assert_type(pairwise_distances_chunked(X, reduce_func=in_place), Generator[None])
assert_type(pairwise_distances_chunked(X, reduce_func=to_list), Generator[list[float]])
assert_type(pairwise_distances_chunked(X, reduce_func=to_sparse), Generator[sp.csr_matrix[np.float64]])
assert_type(pairwise_distances_chunked(X_csr, Y_csr, reduce_func=row_sums), Generator[onp.Array1D[np.float64]])
assert_type(pairwise_distances_chunked(X_any, X_any, reduce_func=row_sums), Generator[onp.Array1D[np.float64]])
assert_type(
    pairwise_distances_chunked(X, Y, reduce_func=row_sums, metric="manhattan", n_jobs=1, working_memory=1),
    Generator[onp.Array1D[np.float64]],
)
assert_type(
    pairwise_distances_chunked(X, reduce_func=row_sums, metric="minkowski", n_jobs=np.int64(1), working_memory=0.5, p=1),
    Generator[onp.Array1D[np.float64]],
)
assert_type(pairwise_distances_chunked(X, reduce_func=row_sums, metric=manhattan), Generator[onp.Array1D[np.float64]])
assert_type(pairwise_distances_chunked(X, reduce_func=row_sums, metric=untyped), Generator[onp.Array1D[np.float64]])
assert_type(pairwise_distances_chunked(X_unknown, reduce_func=row_sums), Generator[onp.Array1D[np.float64]])
assert_type(pairwise_distances_chunked(X_csr_unknown, reduce_func=row_sums), Generator[onp.Array1D[np.float64]])
assert_type(
    pairwise_distances_chunked(X, None, reduce_func=row_sums, n_jobs=None, working_memory=None),
    Generator[onp.Array1D[np.float64]],
)
assert_type(
    pairwise_distances_chunked(X_csr, reduce_func=row_sums, metric="manhattan", n_jobs=np.int64(1), working_memory=np.float32(1)),
    Generator[onp.Array1D[np.float64]],
)
assert_type(pairwise_distances_chunked(D, reduce_func=row_sums, metric=metric), Generator[onp.Array1D[np.float64]])
assert_type(pairwise_distances_chunked(D_csr, reduce_func=to_list, metric="precomputed"), Generator[list[float]])
assert_type(pairwise_distances_chunked(words, reduce_func=to_list, metric=edit_distance), Generator[list[float]])
assert_type(
    pairwise_distances_chunked(
        words, None, reduce_func=to_list, metric=edit_distance, n_jobs=np.int64(1), working_memory=np.float32(1)
    ),
    Generator[list[float]],
)
assert_type(
    pairwise_distances_chunked(words, reduce_func=to_list, metric=edit_distance, n_jobs=None, working_memory=None),
    Generator[list[float]],
)
assert_type(pairwise_distances_chunked([0.0, 1.0, 3.0], reduce_func=to_list, metric=minkowski, p=1), Generator[list[float]])
assert_type(
    pairwise_distances_chunked(words, words_array, reduce_func=to_list, metric=edit_distance, n_jobs=1, working_memory=1),
    Generator[list[float]],
)

pairwise_distances_chunked()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, Y, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, metric="nope")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, metric="infinity")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, metric=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, metric=not_a_metric)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, n_jobs="1")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, working_memory="64")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(D_csr, metric="precomputed", n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(D_csr, metric="precomputed", working_memory="64")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(D_csr, "Y", metric="precomputed")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(words)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(words, metric="euclidean")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, words)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(None, metric=edit_distance)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(words, 1.5, metric=edit_distance)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(words, metric=edit_distance, n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(words, metric=edit_distance, working_memory="64")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# a `reduce_func` takes a chunk and the index of its first row, and returns a value for each row of the chunk
pairwise_distances_chunked(X, reduce_func=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, reduce_func=to_number)  # type: ignore[type-var]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, reduce_func=no_start)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, row_sums)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, Y, row_sums)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(None, reduce_func=row_sums)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, "Y", reduce_func=row_sums)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, reduce_func=row_sums, metric="nope")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, reduce_func=row_sums, n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(X, reduce_func=row_sums, working_memory="64")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(words, reduce_func=to_list)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(words, reduce_func=to_list, metric="euclidean")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(words, 1.5, reduce_func=to_list, metric=edit_distance)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(words, reduce_func=to_number, metric=edit_distance)  # type: ignore[type-var, arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(words, reduce_func=no_start, metric=edit_distance)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(None, reduce_func=to_list, metric=edit_distance)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(words, reduce_func=to_list, metric=edit_distance, n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_distances_chunked(words, reduce_func=to_list, metric=edit_distance, working_memory="64")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The kernels by their name are an array of floats with two dimensions.

assert_type(pairwise_kernels(X), _Float2D)
assert_type(pairwise_kernels(X, Y), _Float2D)
assert_type(pairwise_kernels(X, Y, "rbf"), _Float2D)
assert_type(pairwise_kernels(X=X, Y=Y, metric="linear"), _Float2D)
assert_type(pairwise_kernels(X, None, "linear", filter_params=False, n_jobs=None), _Float2D)
assert_type(pairwise_kernels(X, Y).shape, tuple[int, int])
assert_type(pairwise_kernels(X_list, X_list), _Float2D)
assert_type(pairwise_kernels([[0, 1], [1, 1.5]], [[1, 0]]), _Float2D)
assert_type(pairwise_kernels(X_f32, X_int), _Float2D)
assert_type(pairwise_kernels(X_csr, Y_csr), _Float2D)
assert_type(pairwise_kernels(X_coo, Y), _Float2D)
assert_type(pairwise_kernels(X, Y_csr), _Float2D)
assert_type(pairwise_kernels(X_any, X_any), _Float2D)
assert_type(pairwise_kernels(X_csr, Y_csr, "rbf"), _Float2D)
assert_type(pairwise_kernels(X_any, metric="rbf"), _Float2D)
assert_type(pairwise_kernels(X_unknown), _Float2D)
assert_type(pairwise_kernels(X_unknown, X_unknown, "rbf"), _Float2D)
assert_type(pairwise_kernels(X_csr_unknown), _Float2D)
assert_type(pairwise_kernels(X_csr_unknown, metric="rbf"), _Float2D)
# sparse features with each option
assert_type(pairwise_kernels(X_csr, None, "rbf", filter_params=np.True_, n_jobs=np.int64(1)), _Float2D)
assert_type(pairwise_kernels(X_csr, Y_csr, "rbf", filter_params=False, n_jobs=None, gamma=0.5), _Float2D)
assert_type(pairwise_kernels(X, metric="additive_chi2"), _Float2D)
assert_type(pairwise_kernels(X, metric="chi2"), _Float2D)
assert_type(pairwise_kernels(X, metric="linear"), _Float2D)
assert_type(pairwise_kernels(X, metric="polynomial"), _Float2D)
assert_type(pairwise_kernels(X, metric="poly"), _Float2D)
assert_type(pairwise_kernels(X, metric="rbf"), _Float2D)
assert_type(pairwise_kernels(X, metric="laplacian"), _Float2D)
assert_type(pairwise_kernels(X, metric="sigmoid"), _Float2D)
assert_type(pairwise_kernels(X, metric="cosine"), _Float2D)
# a known limit: sparse data is accepted with each name, but the two chi-squared kernels raise for it
assert_type(pairwise_kernels(X_csr, metric="chi2"), _Float2D)
assert_type(pairwise_kernels(X, metric=kernel_name), _Float2D)
assert_type(pairwise_kernels(X_csr, metric=kernel_name), _Float2D)
# the other keywords are passed to the kernel, without those that it does not have if `filter_params=True`
assert_type(pairwise_kernels(X, metric="rbf", gamma=0.5), _Float2D)
assert_type(pairwise_kernels(X, Y, "polynomial", degree=2, coef0=0), _Float2D)
assert_type(pairwise_kernels(X, metric="rbf", filter_params=True, degree=2), _Float2D)
assert_type(pairwise_kernels(X, metric="rbf", filter_params=np.True_, degree=2), _Float2D)
assert_type(pairwise_kernels(X, n_jobs=2), _Float2D)
assert_type(pairwise_kernels(X, n_jobs=np.int64(1)), _Float2D)

# with "precomputed", the data are the values of the kernel, which are returned: a sparse matrix in the CSR format
assert_type(pairwise_kernels(D, metric="precomputed"), _Float2D)
assert_type(pairwise_kernels(D, None, "precomputed"), _Float2D)
assert_type(pairwise_kernels(D_list, metric="precomputed"), _Float2D)
assert_type(pairwise_kernels(D_f32, metric="precomputed"), _Float2D)
assert_type(pairwise_kernels(D, metric=kernel), _Float2D)
assert_type(pairwise_kernels(D, None, kernel, filter_params=True, n_jobs=1), _Float2D)
assert_type(pairwise_kernels(D_unknown, metric="precomputed"), _Float2D)
assert_type(pairwise_kernels(D_unknown, D_unknown, "precomputed"), _Float2D)
assert_type(pairwise_kernels(D, metric="precomputed", filter_params=np.True_, n_jobs=np.int64(1)), _Float2D)
assert_type(pairwise_kernels(D, D_csr, "precomputed", filter_params=False, n_jobs=None, gamma=0.5), _Float2D)
assert_type(pairwise_kernels(D_csr, metric="precomputed"), _CSR)
assert_type(pairwise_kernels(D_csr, None, "precomputed"), _CSR)
assert_type(pairwise_kernels(D_csr, D, "precomputed"), _CSR)
assert_type(pairwise_kernels(D_coo, metric="precomputed"), _CSR)
assert_type(pairwise_kernels(X=D_csr, Y=D_csr, metric="precomputed"), _CSR)
assert_type(pairwise_kernels(D_csr, None, "precomputed", filter_params=True, n_jobs=1), _CSR)
assert_type(pairwise_kernels(D_csr, metric="precomputed", filter_params=np.False_, n_jobs=np.int64(1)), _CSR)
assert_type(pairwise_kernels(D_csr_unknown, metric="precomputed"), _CSR)
assert_type(pairwise_kernels(D_coo, None, "precomputed"), _CSR)
assert_type(pairwise_kernels(D_csr, D_csr, "precomputed"), _CSR)
assert_type(pairwise_kernels(D_csr, D, metric="precomputed"), _CSR)
assert_type(pairwise_kernels(D_csr, None, metric="precomputed"), _CSR)
assert_type(pairwise_kernels(D_csr, None, "precomputed", filter_params=np.True_, n_jobs=np.int64(1)), _CSR)
assert_type(pairwise_kernels(D_csr, D, "precomputed", filter_params=False, n_jobs=None, gamma=0.5), _CSR)
assert_type(pairwise_kernels(D_csr, metric="precomputed", filter_params=True, n_jobs=None, gamma=0.5), _CSR)
# an array or a sparse matrix for the calls that can give both
assert_type(pairwise_kernels(D_any, metric="precomputed"), _Float2D | _CSR)
assert_type(pairwise_kernels(D_any, None, "precomputed"), _Float2D | _CSR)
assert_type(pairwise_kernels(D_csr, metric=kernel), _Float2D | _CSR)
assert_type(pairwise_kernels(D_any, D_any, "precomputed", filter_params=np.True_, n_jobs=1), _Float2D | _CSR)

# with a function, the samples can be of any kind
assert_type(pairwise_kernels(X, metric=manhattan), _Float2D)
assert_type(pairwise_kernels(X, Y, manhattan), _Float2D)
assert_type(pairwise_kernels(X_csr, metric=minkowski, p=1), _Float2D)
assert_type(pairwise_kernels(X, metric=minkowski, p=1), _Float2D)
assert_type(pairwise_kernels(X, metric=untyped), _Float2D)
assert_type(pairwise_kernels(X_unknown, metric=untyped), _Float2D)
assert_type(pairwise_kernels(words, metric=edit_distance), _Float2D)
assert_type(pairwise_kernels(words, None, edit_distance), _Float2D)
assert_type(pairwise_kernels(words, None, metric=edit_distance), _Float2D)
assert_type(pairwise_kernels(words, words, edit_distance), _Float2D)
assert_type(pairwise_kernels(words_array, words_array, metric=edit_distance), _Float2D)
assert_type(pairwise_kernels(X=words, Y=words_array, metric=edit_distance), _Float2D)
assert_type(pairwise_kernels(words, None, edit_distance, filter_params=False, n_jobs=1), _Float2D)
assert_type(pairwise_kernels(words, metric=edit_distance, filter_params=np.False_, n_jobs=np.int64(1)), _Float2D)
assert_type(pairwise_kernels(words, metric=edit_distance, filter_params=False, n_jobs=None), _Float2D)
assert_type(pairwise_kernels(words, None, edit_distance, filter_params=np.False_, n_jobs=np.int64(1)), _Float2D)
assert_type(pairwise_kernels(words, words, edit_distance, filter_params=False, n_jobs=None), _Float2D)
assert_type(pairwise_kernels([0.0, 1.0, 3.0], metric=minkowski, p=1), _Float2D)
assert_type(pairwise_kernels([0.0, 1.0, 3.0], None, minkowski, p=1), _Float2D)

pairwise_kernels()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(X, "Y")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(X, Y, "linear", False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels([0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(X, metric="nope")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(X, metric="euclidean")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(X, metric=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(X, metric=not_a_metric)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(X, filter_params=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(X, filter_params=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(X, n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(X, n_jobs="1")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(D_csr, metric="precomputed", filter_params=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(D_csr, None, "precomputed", n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(D_csr, "Y", "precomputed")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(D_csr, None, "precomputed", False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(D_csr, None, "precomputed", filter_params=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(D_csr, metric="precomputed", n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(words)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(words, metric="linear")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(words, metric="precomputed")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(X, words)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(None, metric=edit_distance)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(words, 1.5, edit_distance)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(words, 1.5, metric=edit_distance)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(None, None, edit_distance)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(words, None, "linear")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(words, None, edit_distance, False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(words, metric=edit_distance, filter_params=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(words, None, edit_distance, n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(words, None, edit_distance, filter_params=1)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
pairwise_kernels(words, metric=edit_distance, n_jobs=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The dictionaries that map the name of a metric or of a kernel to its function, and the lists of names

assert_type(PAIRED_DISTANCES, dict[str, Callable[[onp.ToFloat2D | Sparse, onp.ToFloat2D | Sparse], _Float1D]])
assert_type(PAIRED_DISTANCES["l1"](X, Z), _Float1D)
assert_type(PAIRWISE_DISTANCE_FUNCTIONS, dict[str, Callable[..., _Float2D] | None])
assert_type(PAIRWISE_DISTANCE_FUNCTIONS["precomputed"], Callable[..., _Float2D] | None)
assert_type(distance_metrics(), dict[str, Callable[..., _Float2D] | None])
assert_type(PAIRWISE_KERNEL_FUNCTIONS, dict[str, Callable[..., _Float2D | _CSR]])
assert_type(PAIRWISE_KERNEL_FUNCTIONS["rbf"](X, gamma=0.5), _Float2D | _CSR)
assert_type(kernel_metrics(), dict[str, Callable[..., _Float2D | _CSR]])
assert_type(kernel_metrics()["linear"](X_csr, dense_output=False), _Float2D | _CSR)
assert_type(KERNEL_PARAMS, dict[str, tuple[()] | frozenset[str]])
assert_type(KERNEL_PARAMS["rbf"], tuple[()] | frozenset[str])
assert_type(PAIRWISE_BOOLEAN_FUNCTIONS, list[str])
assert_type(_VALID_METRICS, list[str])
assert_type(_NAN_METRICS, list[str])

distance_metrics("euclidean")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
kernel_metrics("linear")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
PAIRED_DISTANCES["l1"](X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
PAIRED_DISTANCES[0]  # type: ignore[index]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-index]
PAIRWISE_DISTANCE_FUNCTIONS[0]  # type: ignore[index]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-index]
PAIRWISE_DISTANCE_FUNCTIONS["precomputed"](X)  # type: ignore[misc]  # pyright: ignore[reportOptionalCall]  # pyrefly: ignore[not-callable]
PAIRWISE_KERNEL_FUNCTIONS[0]  # type: ignore[index]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-index]
KERNEL_PARAMS[0]  # type: ignore[index]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-index]
PAIRWISE_BOOLEAN_FUNCTIONS["dice"]  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[bad-index]
_VALID_METRICS["euclidean"]  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[bad-index]
_NAN_METRICS["nan_euclidean"]  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[bad-index]

###
# The functions that check the data return them as arrays of floats with two dimensions, or as sparse data in the CSR format.

assert_type(check_pairwise_arrays(X, Y), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_pairwise_arrays(X=X, Y=Y), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_pairwise_arrays(X, None), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(
    check_pairwise_arrays(
        X, Y, precomputed=False, dtype="infer_float", accept_sparse="csr", ensure_all_finite=True, ensure_2d=True, copy=False
    ),
    tuple[_Float2D | _CSR, _Float2D | _CSR],
)
assert_type(check_pairwise_arrays(X_list, X_csr), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_pairwise_arrays(X_coo, X_int), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_pairwise_arrays(X_csr, X_list), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_pairwise_arrays(X, X_coo), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_pairwise_arrays(X_unknown, None), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_pairwise_arrays(X_csr_unknown, X_unknown), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_pairwise_arrays(D, X, precomputed=True), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_pairwise_arrays(X, None, ensure_all_finite="allow-nan"), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_pairwise_arrays(X, None, ensure_all_finite=False, copy=True), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_pairwise_arrays(X, Y, accept_sparse=False), tuple[_Float2D, _Float2D])
assert_type(
    check_pairwise_arrays(
        D,
        None,
        precomputed=flag,
        dtype="infer_float",
        accept_sparse=False,
        ensure_all_finite="allow-nan",
        ensure_2d=True,
        copy=flag,
    ),
    tuple[_Float2D, _Float2D],
)
# with another dtype or format, or with data that can have one dimension, only the array is described
assert_type(check_pairwise_arrays(X_csr, None, accept_sparse=True), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X_csr, None, accept_sparse="csc"), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X_csr, None, accept_sparse=["csc", "coo"]), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X_csr, None, accept_sparse=("csc",)), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X, None, accept_sparse=False, dtype="float32"), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X, None, accept_sparse=False, ensure_2d=flag), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X, None, dtype=None), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X_unknown, None, dtype=None), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X_csr, None, dtype=None, accept_sparse=True), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X_csr, None, dtype=None, accept_sparse=("csr",)), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X, None, dtype=np.float32), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X, None, dtype=bool), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X, None, dtype="float32"), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X, None, dtype=np.dtype(np.float32)), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X, None, dtype=[np.float64, np.float32]), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X, None, dtype=(np.float64, np.float32)), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(X, None, ensure_2d=flag), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(words, None, dtype=None, ensure_2d=False), tuple[_Checked, _Checked])
assert_type(check_pairwise_arrays(words, words_array, dtype=None, ensure_2d=False), tuple[_Checked, _Checked])
assert_type(
    check_pairwise_arrays(
        D, X_csr, precomputed=True, dtype=None, accept_sparse=["csr"], ensure_all_finite="allow-nan", ensure_2d=False, copy=True
    ),
    tuple[_Checked, _Checked],
)

check_pairwise_arrays(X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_pairwise_arrays(None, Y)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_pairwise_arrays(X, 1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_pairwise_arrays(X, Y, True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
check_pairwise_arrays(X, Y, dtype=1.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_pairwise_arrays(X_csr, None, accept_sparse=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_pairwise_arrays(X, Y, ensure_all_finite="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_pairwise_arrays(X, None, dtype=None, ensure_all_finite="yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_pairwise_arrays(X_csr, None, dtype=None, accept_sparse=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# these options are only used for their truth
check_pairwise_arrays(X, Y, precomputed=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_pairwise_arrays(X, Y, ensure_2d=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
check_pairwise_arrays(X, Y, copy=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

assert_type(check_paired_arrays(X, Z), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_paired_arrays(X=X, Y=Z), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_paired_arrays(X, None), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_paired_arrays(X_list, X_list), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_paired_arrays(X_csr, Z_csr), tuple[_Float2D | _CSR, _Float2D | _CSR])
assert_type(check_paired_arrays(X_coo, X_int), tuple[_Float2D | _CSR, _Float2D | _CSR])

check_paired_arrays(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
check_paired_arrays(None, Z)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_paired_arrays(X, "Z")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_paired_arrays([0.0, 1.0], Z)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_paired_arrays(X, [0.0, 1.0])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_paired_arrays(words, words)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The private functions

# the array namespace of the data
xp: ModuleType

type _FloatDType = type[np.float32 | float]
assert_type(_return_float_dtype(X, Y), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_return_float_dtype(X=X, Y=Y), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_return_float_dtype(X, None), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_return_float_dtype(X_list, X_csr), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_return_float_dtype(X_coo, X_f32), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_return_float_dtype(X_csr, X_list), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_return_float_dtype(X, X_coo), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_return_float_dtype(words, words_array), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_find_floating_dtype_allow_sparse(X, Y, xp), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_find_floating_dtype_allow_sparse(X=X, Y=Y, xp=xp), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_find_floating_dtype_allow_sparse(X_list, None, xp), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_find_floating_dtype_allow_sparse(X, X_list, xp), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_find_floating_dtype_allow_sparse(words, words_array, xp), tuple[_Checked, _Checked | None, _FloatDType])
# without the namespace, this only works for sparse data
assert_type(_find_floating_dtype_allow_sparse(X_csr, None), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_find_floating_dtype_allow_sparse(X_csr, X_coo), tuple[_Checked, _Checked | None, _FloatDType])
assert_type(_find_floating_dtype_allow_sparse(X_coo, Y_csr, None), tuple[_Checked, _Checked | None, _FloatDType])

_return_float_dtype(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_return_float_dtype(X, Y, xp)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
_find_floating_dtype_allow_sparse(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_find_floating_dtype_allow_sparse(X, Y, "numpy")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the data are not checked: numpy turns anything into an array
_return_float_dtype(None, Y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_return_float_dtype(X, 1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_find_floating_dtype_allow_sparse(None, Y, xp)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_find_floating_dtype_allow_sparse(X, 1.5, xp)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the squared norms as `euclidean_distances` passes them on, and with the shapes that the chunks need
YY_array: onp.Array2D[np.float64]
X_csr_f32: sp.csr_array[np.float32]
XX_int: onp.Array1D[np.int64]

assert_type(_euclidean_distances(X, Y), _Float2D)
assert_type(_euclidean_distances(X=X, Y=Y, X_norm_squared=None, Y_norm_squared=None, squared=False), _Float2D)
assert_type(_euclidean_distances(X, Y, XX_column, YY_array, True), _Float2D)
assert_type(_euclidean_distances(X, Y, XX, YY), _Float2D)
assert_type(_euclidean_distances(X, Y, XX_int), _Float2D)
assert_type(_euclidean_distances(X_f32, X_f32), _Float2D)
assert_type(_euclidean_distances(X_csr, Y_csr), _Float2D)
assert_type(_euclidean_distances(X_csr_f32, X_csr_f32), _Float2D)
assert_type(_euclidean_distances(X, Y).shape, tuple[int, int])
assert_type(_euclidean_distances_upcast(X_f32, None, X_f32), onp.Array2D[np.float32])
assert_type(_euclidean_distances_upcast(X=X_f32, XX=None, Y=X_f32, YY=None, batch_size=None), onp.Array2D[np.float32])
assert_type(_euclidean_distances_upcast(X, XX_column, Y, YY_array, 3), onp.Array2D[np.float32])
assert_type(_euclidean_distances_upcast(X_csr_f32, Y=X_csr_f32, batch_size=np.int64(3)), onp.Array2D[np.float32])
assert_type(_euclidean_distances_upcast(X_csr, Y=Y_csr), onp.Array2D[np.float32])

_euclidean_distances(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_euclidean_distances(X_list, Y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_euclidean_distances(X, X_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_euclidean_distances(X, Y, XX_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_euclidean_distances(X, Y, None, YY_row)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_euclidean_distances_upcast()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_euclidean_distances_upcast(X_list, Y=X_f32)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_euclidean_distances_upcast(X_f32, Y=X_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_euclidean_distances_upcast(X_f32, None, X_f32, YY_row)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_euclidean_distances_upcast(X_f32, Y=X_f32, batch_size=1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_euclidean_distances_upcast(X_f32, Y=X_f32, batch_size="3")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# these need arrays of floats, which they do not check, and `squared` is only used for its truth
_euclidean_distances(X_int, Y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_euclidean_distances(X, X_int)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_euclidean_distances(X, Y, None, None, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# a list of norms is not rejected by scikit-learn, but it gives wrong distances: the norms have to be a column
_euclidean_distances_upcast(X_f32, XX_list, X_f32)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the two functions that reduce a chunk of distances to the nearest sample
assert_type(_argmin_min_reduce(D, 0), tuple[_Indices, _Float1D])
assert_type(_argmin_min_reduce(dist=D_f32, start=np.int64(3)), tuple[_Indices, _Float1D])
assert_type(_argmin_reduce(D, 0), _Indices)
assert_type(_argmin_reduce(dist=D_f32, start=np.int64(3)), _Indices)

_argmin_min_reduce(D)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_argmin_min_reduce(D_list, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_argmin_reduce(D)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
# sparse distances are not rejected by scikit-learn, but they give a matrix with two dimensions
_argmin_min_reduce(D_csr, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_argmin_reduce(D_csr, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# `start` is not used, and `_argmin_reduce` also works with a list
_argmin_min_reduce(D, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_argmin_reduce(D, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_argmin_reduce(D_list, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# a part of a distance matrix that is written in place
out: onp.Array2D[np.float64]
# a function without parameters, so that only the slice can be missing in a call
no_distances: Callable[[], onp.Array2D[np.float64]]

assert_type(_transposed_dist_wrapper(euclidean_distances, out, slice(0, 5), X, Y), None)
assert_type(_transposed_dist_wrapper(euclidean_distances, out, slice(0, 5), X, Y, squared=True), None)
assert_type(_transposed_dist_wrapper(manhattan_distances, out, slice(0, 5), X, Y=Y), None)
assert_type(_transposed_dist_wrapper(dist_func=manhattan_distances, dist_matrix=out, slice_=slice(0, 5), X=X, Y=Y), None)
assert_type(_transposed_dist_wrapper(no_distances, out, slice(0, 5)), None)

_transposed_dist_wrapper(no_distances, out)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_transposed_dist_wrapper(euclidean_distances, out)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_transposed_dist_wrapper(euclidean_distances, out, slice(0, 5))  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_transposed_dist_wrapper(euclidean_distances, out, slice(0, 5), X, Y, nope=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
_transposed_dist_wrapper(euclidean_distances, out, slice(0, 5), None, Y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_transposed_dist_wrapper(euclidean_distances, out, 0, X, Y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_transposed_dist_wrapper(euclidean_distances, D_list, slice(0, 5), X, Y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_transposed_dist_wrapper(None, out, slice(0, 5), X, Y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportCallIssue]  # pyrefly: ignore[bad-argument-type]
_transposed_dist_wrapper(edit_distance, out, slice(0, 5), "a", "b")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_parallel_pairwise(X, Y, euclidean_distances, None), _Float2D | _CSR)
assert_type(_parallel_pairwise(X=X, Y=None, func=euclidean_distances, n_jobs=1), _Float2D | _CSR)
assert_type(_parallel_pairwise(X_list, X_list, manhattan_distances, np.int64(2)), _Float2D | _CSR)
assert_type(_parallel_pairwise(X, Y, polynomial_kernel, 2, degree=2), _Float2D | _CSR)
assert_type(_parallel_pairwise(X_csr, None, linear_kernel, 1, dense_output=False), _Float2D | _CSR)
assert_type(_pairwise_callable(X, Y, manhattan), _Float2D)
assert_type(_pairwise_callable(X=X, Y=None, metric=manhattan, ensure_all_finite=True), _Float2D)
assert_type(_pairwise_callable(X_csr, Y_csr, minkowski, "allow-nan", p=1), _Float2D)
assert_type(_pairwise_callable(words, None, edit_distance, False), _Float2D)
assert_type(_pairwise_callable(words, words_array, edit_distance), _Float2D)

_parallel_pairwise(X, Y, euclidean_distances)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_parallel_pairwise(None, Y, euclidean_distances, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_parallel_pairwise(X, 1.5, euclidean_distances, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_parallel_pairwise(X, Y, None, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_parallel_pairwise(X, Y, edit_distance, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_parallel_pairwise(X, Y, euclidean_distances, "2")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pairwise_callable(X, Y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_pairwise_callable(None, Y, manhattan)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pairwise_callable(X, 1.5, manhattan)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pairwise_callable(X, Y, "euclidean")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pairwise_callable(X, Y, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pairwise_callable(X, Y, not_a_metric)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pairwise_callable(X, Y, manhattan, "yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# what a `reduce_func` returned for a chunk with 8 rows
assert_type(_check_chunk_size(None, 8), None)
assert_type(_check_chunk_size(XX, 8), None)
assert_type(_check_chunk_size((XX, XX_list), 8), None)
assert_type(_check_chunk_size(reduced=XX_list, chunk_size=np.int64(8)), None)

_check_chunk_size(XX)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_chunk_size(XX, "8")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_chunk_size(XX, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

type _Params = dict[str, onp.ArrayND[npc.floating]]
assert_type(_precompute_metric_params(X, X), _Params)
assert_type(_precompute_metric_params(X=X, Y=X, metric=None), _Params)
assert_type(_precompute_metric_params(X, X, "seuclidean"), _Params)
assert_type(_precompute_metric_params(X, X, metric="mahalanobis"), _Params)
assert_type(_precompute_metric_params(X, Y, "seuclidean", V=XX), _Params)
assert_type(_precompute_metric_params(X_csr, None, manhattan), _Params)
assert_type(_precompute_metric_params(words, words_array, edit_distance), _Params)

_precompute_metric_params(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
# the data and the metric are only looked at for the two metrics that need a parameter
_precompute_metric_params(None, X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_precompute_metric_params(X, 1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_precompute_metric_params(X, X, 5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
