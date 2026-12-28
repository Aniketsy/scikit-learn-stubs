from collections.abc import Callable, Generator, Sequence
from types import ModuleType
from typing import Any, Final, Literal, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Bool, Float, Int, Sparse, ToFloat1D2D

###
# The metrics

# The names in `_VALID_METRICS`: the metrics of scikit-learn, and those of `scipy.spatial.distance`
# NOTE: "wminkowski" is in that list, although scipy does not have that metric anymore: it raises a `ValueError`.
# NOTE: "sokalmichener" is not in that list with scipy 1.17 and later, which does not have that metric anymore either.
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
# The same names, and "precomputed" for a matrix of distances
type _Metric = _MetricName | Literal["precomputed"]
# The metrics of `pairwise_distances_argmin` and `pairwise_distances_argmin_min`, which also take the names in
# `ArgKmin.valid_metrics()`
type _ArgminMetric = _MetricName | Literal["infinity", "p", "sokalmichener"]
# The names in `PAIRED_DISTANCES`
type _PairedMetric = Literal["cosine", "euclidean", "l2", "l1", "manhattan", "cityblock"]
# The names in `PAIRWISE_KERNEL_FUNCTIONS`
type _KernelName = Literal["additive_chi2", "chi2", "linear", "polynomial", "poly", "rbf", "laplacian", "sigmoid", "cosine"]
# The same names, and "precomputed" for a kernel matrix
type _Kernel = _KernelName | Literal["precomputed"]
# A function that returns the distance between two samples, or the value of a kernel for them. It is called with the two
# rows of `X`, which are arrays (or sparse matrices with one row if `X` is sparse), and with the `**kwds`.
type _MetricFunc = Callable[..., onp.ToFloat]

###
# The data and the results

# Samples of any kind, e.g. a list of strings. Only a function can compare these, so that they are the data of
# `pairwise_distances`, `pairwise_distances_chunked` and `pairwise_kernels` with a function as the metric. They have one
# or two dimensions.
type _ToSamples = Sequence[object] | onp.CanArrayND[np.generic] | Sparse
# A dtype for `check_pairwise_arrays`: the type of a number or of a numpy scalar, a dtype, or its name
type _ToDType = type[complex | np.generic] | np.dtype[Any] | str

# The dtype of the results: `float64`, and `float32` if `X` and `Y` are both `float32`
type _Floating = np.float32 | np.float64
type _Float1D = onp.Array1D[_Floating]
type _Float2D = onp.Array2D[_Floating]
# A sparse result: a CSR matrix or a CSR array
type _CSR = sp.csr_matrix[_Floating] | sp.csr_array[_Floating]

# What the `reduce_func` of `pairwise_distances_chunked` returns for a chunk of the distance matrix: nothing, something
# that has a value for each row of the chunk, or a tuple of such
type _Reduced = onp.ArrayND[Any] | list[Any] | Sparse
type _ToReduced = _Reduced | tuple[_Reduced, ...] | None

###
# NOTE: The data of these functions are the features of the samples: numbers in two dimensions, with a row for each
# sample. `Y` holds a second set of samples. Without it, the samples of `X` are compared with each other.
# NOTE: The results are `float64`. Most functions return `float32` if `X` and `Y` are both `float32`.

# NOTE: The first two values are `X` and `Y`: as arrays, unless they are sparse or `None`. The third one is `np.float32`
# or `float`. With the arrays of another library, it is a dtype of that library instead, which is not described here.
def _return_float_dtype(
    X: _ToSamples, Y: _ToSamples | None
) -> tuple[onp.ArrayND[Any] | Any, onp.ArrayND[Any] | Any | None, type[np.float32 | float]]: ...

# NOTE: `xp` is the array namespace of the data. Without it, this only works for sparse data.
def _find_floating_dtype_allow_sparse(
    X: _ToSamples, Y: _ToSamples | None, xp: ModuleType | None = None
) -> tuple[onp.ArrayND[Any] | Any, onp.ArrayND[Any] | Any | None, type[np.float32 | float]]: ...

# NOTE: This returns `X` and `Y` as arrays of floats with two dimensions, or sparse data in the CSR format. `Y` is `X` if it
# was `None`. The options change that: `dtype` the dtype (`None` keeps the one of the data), `accept_sparse` the format, and
# `ensure_2d=False` allows one dimension.
# NOTE: `X` and `Y` are the data to check, so that the overloads take the same: they only differ in the options.
@overload  # floats in two dimensions (default)
def check_pairwise_arrays(
    X: _ToSamples,
    Y: _ToSamples | None,
    *,
    precomputed: bool = False,
    dtype: Literal["infer_float"] = "infer_float",
    accept_sparse: Literal["csr"] = "csr",
    ensure_all_finite: bool | Literal["allow-nan"] = True,
    ensure_2d: Literal[True] = True,
    copy: bool = False,
) -> tuple[_Float2D | _CSR, _Float2D | _CSR]: ...
@overload  # the same, without sparse data
def check_pairwise_arrays(
    X: _ToSamples,
    Y: _ToSamples | None,
    *,
    precomputed: bool = False,
    dtype: Literal["infer_float"] = "infer_float",
    accept_sparse: Literal[False],
    ensure_all_finite: bool | Literal["allow-nan"] = True,
    ensure_2d: Literal[True] = True,
    copy: bool = False,
) -> tuple[_Float2D, _Float2D]: ...
@overload  # another dtype, another format, or data with one dimension
def check_pairwise_arrays(
    X: _ToSamples,
    Y: _ToSamples | None,
    *,
    precomputed: bool = False,
    dtype: _ToDType | list[_ToDType] | tuple[_ToDType, ...] | None = "infer_float",
    accept_sparse: str | bool | list[str] | tuple[str, ...] = "csr",
    ensure_all_finite: bool | Literal["allow-nan"] = True,
    ensure_2d: bool = True,
    copy: bool = False,
) -> tuple[onp.ArrayND[Any] | Any, onp.ArrayND[Any] | Any]: ...

# NOTE: `Y` has no default here either, but it can be `None`.
def check_paired_arrays(
    X: onp.ToFloat2D | Sparse, Y: onp.ToFloat2D | Sparse | None
) -> tuple[_Float2D | _CSR, _Float2D | _CSR]: ...

###
# The distances between each sample of `X` and each sample of `Y`: an array with a row for each sample of `X` and a
# column for each sample of `Y`

# NOTE: The squared norms of the samples have one dimension, or two with shape `(n_samples, 1)` or `(1, n_samples)`.
def euclidean_distances(
    X: onp.ToFloat2D | Sparse,
    Y: onp.ToFloat2D | Sparse | None = None,
    *,
    Y_norm_squared: ToFloat1D2D | None = None,
    squared: Bool = False,
    X_norm_squared: ToFloat1D2D | None = None,
) -> _Float2D: ...

# NOTE: The private functions of the euclidean distances need data that `check_pairwise_arrays` has checked: arrays of
# floats or sparse matrices in the CSR format, and the squared norms as arrays.
def _euclidean_distances(
    X: _Float2D | _CSR,
    Y: _Float2D | _CSR,
    X_norm_squared: onp.ArrayND[npc.floating | npc.integer] | None = None,
    Y_norm_squared: onp.ArrayND[npc.floating | npc.integer] | None = None,
    squared: bool = False,
) -> _Float2D: ...

# NOTE: Unlike the other functions, this one does not take a sparse matrix.
# NOTE: `missing_values` can also be `pandas.NA`, which is not described here.
def nan_euclidean_distances(
    X: onp.ToFloat2D, Y: onp.ToFloat2D | None = None, *, squared: Bool = False, missing_values: Float = ..., copy: Bool = True
) -> _Float2D: ...

# NOTE: `Y` is needed: its default of `None` is in the signature, but it raises an `AttributeError`.
# NOTE: The squared norms have the shapes `(n_samples_X, 1)` and `(1, n_samples_Y)` here.
def _euclidean_distances_upcast(
    X: _Float2D | _CSR,
    XX: onp.Array2D[np.float64] | None = None,
    Y: _Float2D | _CSR | None = None,
    YY: onp.Array2D[np.float64] | None = None,
    batch_size: Int | None = None,
) -> onp.Array2D[np.float32]: ...

# NOTE: These two are passed to `pairwise_distances_chunked` as its `reduce_func`. They do not use `start`.
def _argmin_min_reduce(dist: _Float2D, start: Int) -> tuple[onp.Array1D[np.intp], _Float1D]: ...
def _argmin_reduce(dist: _Float2D, start: Int) -> onp.Array1D[np.intp]: ...

_VALID_METRICS: Final[list[str]] = ...
_NAN_METRICS: Final[list[str]] = ...

# NOTE: These two return, for each sample of `X`, the index of the nearest sample of `Y`, and the first one also the
# distance to it. With `axis=0` it is the other way around.
# NOTE: `Y` is not optional here.
# NOTE: `axis` is 0 or 1. A numpy integer with one of these values passes the validation as well, which is not described
# here.
def pairwise_distances_argmin_min(
    X: onp.ToFloat2D | Sparse,
    Y: onp.ToFloat2D | Sparse,
    *,
    axis: Literal[0, 1] = 1,
    metric: _ArgminMetric | _MetricFunc = "euclidean",
    metric_kwargs: dict[str, Any] | None = None,
) -> tuple[onp.Array1D[np.intp], _Float1D]: ...
def pairwise_distances_argmin(
    X: onp.ToFloat2D | Sparse,
    Y: onp.ToFloat2D | Sparse,
    *,
    axis: Literal[0, 1] = 1,
    metric: _ArgminMetric | _MetricFunc = "euclidean",
    metric_kwargs: dict[str, Any] | None = None,
) -> onp.Array1D[np.intp]: ...

# NOTE: These two always return `float64`.
def haversine_distances(X: onp.ToFloat2D | Sparse, Y: onp.ToFloat2D | Sparse | None = None) -> onp.Array2D[np.float64]: ...
def manhattan_distances(X: onp.ToFloat2D | Sparse, Y: onp.ToFloat2D | Sparse | None = None) -> onp.Array2D[np.float64]: ...
def cosine_distances(X: onp.ToFloat2D | Sparse, Y: onp.ToFloat2D | Sparse | None = None) -> _Float2D: ...

###
# The distance between each sample of `X` and the sample of `Y` in the same row: an array with one dimension

# NOTE: `Y` is not optional here.
def paired_euclidean_distances(X: onp.ToFloat2D | Sparse, Y: onp.ToFloat2D | Sparse) -> _Float1D: ...

# NOTE: With a sparse matrix (not a sparse array) and an array, this returns a `numpy.matrix` of shape `(n_samples, 1)`,
# which is not described here.
def paired_manhattan_distances(X: onp.ToFloat2D | Sparse, Y: onp.ToFloat2D | Sparse) -> _Float1D: ...
def paired_cosine_distances(X: onp.ToFloat2D | Sparse, Y: onp.ToFloat2D | Sparse) -> _Float1D: ...

PAIRED_DISTANCES: Final[dict[str, Callable[[onp.ToFloat2D | Sparse, onp.ToFloat2D | Sparse], _Float1D]]] = ...

# NOTE: Unlike the functions above, this one does not take a sparse matrix.
# NOTE: The `**kwds` are not used.
def paired_distances(
    X: onp.ToFloat2D, Y: onp.ToFloat2D, *, metric: _PairedMetric | _MetricFunc = "euclidean", **kwds: object
) -> _Float1D: ...

###
# The kernels: the value of the kernel for each sample of `X` and each sample of `Y`, as an array like the one of the
# distances

# NOTE: `linear_kernel` and `cosine_similarity` return a sparse matrix with `dense_output=False`, if `X` and `Y` are both
# sparse. The overloads are split by the kind of `X` and `Y` first: only for sparse data does `dense_output` matter.
# NOTE: No overload takes "an array or sparse" as a whole. With one that does, mypy and ty return `Any` for an array or a
# sparse matrix of an unknown dtype, because it would match as well, with another result.
@overload  # `X` is an array
def linear_kernel(X: onp.ToFloat2D, Y: onp.ToFloat2D | Sparse | None = None, dense_output: Bool = True) -> _Float2D: ...
@overload  # `Y` is an array
def linear_kernel(X: Sparse, Y: onp.ToFloat2D, dense_output: Bool = True) -> _Float2D: ...
@overload  # sparse data (default)
def linear_kernel(X: Sparse, Y: Sparse | None = None, dense_output: Literal[True] = True) -> _Float2D: ...
@overload  # sparse data, `dense_output=False` (positional)
def linear_kernel(X: Sparse, Y: Sparse | None, dense_output: Literal[False]) -> _CSR: ...
@overload  # sparse data, `dense_output=False` (keyword)
def linear_kernel(X: Sparse, Y: Sparse | None = None, *, dense_output: Literal[False]) -> _CSR: ...
@overload  # sparse data, `dense_output` is not known (positional)
def linear_kernel(X: Sparse, Y: Sparse | None, dense_output: Bool) -> _Float2D | _CSR: ...
@overload  # sparse data, `dense_output` is not known (keyword)
def linear_kernel(X: Sparse, Y: Sparse | None = None, *, dense_output: Bool) -> _Float2D | _CSR: ...

# NOTE: `gamma` can also be an array, which scikit-learn hides from its error messages and which is not described here.
def polynomial_kernel(
    X: onp.ToFloat2D | Sparse,
    Y: onp.ToFloat2D | Sparse | None = None,
    degree: Float = 3,
    gamma: Float | None = None,
    coef0: Float = 1,
) -> _Float2D: ...
def sigmoid_kernel(
    X: onp.ToFloat2D | Sparse, Y: onp.ToFloat2D | Sparse | None = None, gamma: Float | None = None, coef0: Float = 1
) -> _Float2D: ...
def rbf_kernel(X: onp.ToFloat2D | Sparse, Y: onp.ToFloat2D | Sparse | None = None, gamma: Float | None = None) -> _Float2D: ...

# NOTE: This one always returns `float64`.
def laplacian_kernel(
    X: onp.ToFloat2D | Sparse, Y: onp.ToFloat2D | Sparse | None = None, gamma: Float | None = None
) -> onp.Array2D[np.float64]: ...

# NOTE: The overloads are those of `linear_kernel`.
@overload  # `X` is an array
def cosine_similarity(X: onp.ToFloat2D, Y: onp.ToFloat2D | Sparse | None = None, dense_output: Bool = True) -> _Float2D: ...
@overload  # `Y` is an array
def cosine_similarity(X: Sparse, Y: onp.ToFloat2D, dense_output: Bool = True) -> _Float2D: ...
@overload  # sparse data (default)
def cosine_similarity(X: Sparse, Y: Sparse | None = None, dense_output: Literal[True] = True) -> _Float2D: ...
@overload  # sparse data, `dense_output=False` (positional)
def cosine_similarity(X: Sparse, Y: Sparse | None, dense_output: Literal[False]) -> _CSR: ...
@overload  # sparse data, `dense_output=False` (keyword)
def cosine_similarity(X: Sparse, Y: Sparse | None = None, *, dense_output: Literal[False]) -> _CSR: ...
@overload  # sparse data, `dense_output` is not known (positional)
def cosine_similarity(X: Sparse, Y: Sparse | None, dense_output: Bool) -> _Float2D | _CSR: ...
@overload  # sparse data, `dense_output` is not known (keyword)
def cosine_similarity(X: Sparse, Y: Sparse | None = None, *, dense_output: Bool) -> _Float2D | _CSR: ...

# NOTE: Unlike the other kernels, the two chi-squared kernels do not take a sparse matrix, and the `gamma` of `chi2_kernel`
# cannot be `None`.
def additive_chi2_kernel(X: onp.ToFloat2D, Y: onp.ToFloat2D | None = None) -> _Float2D: ...
def chi2_kernel(X: onp.ToFloat2D, Y: onp.ToFloat2D | None = None, gamma: Float = 1.0) -> _Float2D: ...

###
# The distances and the kernels by the name of the metric

# NOTE: The value of "precomputed" is `None`.
PAIRWISE_DISTANCE_FUNCTIONS: Final[dict[str, Callable[..., _Float2D] | None]] = ...

def distance_metrics() -> dict[str, Callable[..., _Float2D] | None]: ...

# NOTE: The other arguments are passed to `dist_func`, and its result is written to the rows `slice_` of `dist_matrix`.
def _transposed_dist_wrapper[**Tss](
    dist_func: Callable[Tss, onp.ArrayND[Any]],
    dist_matrix: onp.ArrayND[Any],
    slice_: slice,
    *args: Tss.args,
    **kwargs: Tss.kwargs,
) -> None: ...

# NOTE: `func` is called with `X`, `Y` and the `**kwds`. With one job this returns its result, which is sparse for a
# kernel with `dense_output=False`.
def _parallel_pairwise(
    X: _ToSamples, Y: _ToSamples | None, func: Callable[..., _Float2D | _CSR], n_jobs: Int | None, **kwds: object
) -> _Float2D | _CSR: ...
def _pairwise_callable(
    X: _ToSamples,
    Y: _ToSamples | None,
    metric: _MetricFunc,
    ensure_all_finite: bool | Literal["allow-nan"] = True,
    **kwds: object,
) -> _Float2D: ...

# NOTE: This raises an exception if `reduced` is not what a `reduce_func` has to return for a chunk with `chunk_size` rows.
def _check_chunk_size(reduced: object, chunk_size: Int) -> None: ...

# NOTE: This returns the `V` of the metric "seuclidean" or the `VI` of "mahalanobis", unless it is in the `**kwds`.
def _precompute_metric_params(
    X: _ToSamples, Y: _ToSamples | None, metric: str | _MetricFunc | None = None, **kwds: object
) -> dict[str, onp.ArrayND[npc.floating]]: ...

# NOTE: This is a generator of the chunks of the distance matrix, which are arrays: some rows of the matrix each. With
# `metric="precomputed"`, `X` holds the distances, and a sparse `X` gives one chunk: all of it, in the CSR format.
# NOTE: The overloads are those of `pairwise_distances`, without and with a `reduce_func`.
# NOTE: `reduce_func` is called with each chunk and the index of its first row. The generator then gives what it returns:
# `None`, an array, a list or a sparse matrix with a value for each row of the chunk, or a tuple of such.
# NOTE: With a function as the metric, the samples can be of any kind, like in `pairwise_distances`.
# NOTE: The `**kwds` are passed to the metric, e.g. the `p` of "minkowski".
@overload  # the features of the samples (default)
def pairwise_distances_chunked(
    X: onp.ToFloat2D | Sparse,
    Y: onp.ToFloat2D | Sparse | None = None,
    *,
    reduce_func: None = None,
    metric: _MetricName | _MetricFunc = "euclidean",
    n_jobs: Int | None = None,
    working_memory: Float | None = None,
    **kwds: object,
) -> Generator[_Float2D]: ...
@overload  # an array, also of distances
def pairwise_distances_chunked(
    X: onp.ToFloat2D,
    Y: onp.ToFloat2D | Sparse | None = None,
    *,
    reduce_func: None = None,
    metric: _Metric | _MetricFunc = "euclidean",
    n_jobs: Int | None = None,
    working_memory: Float | None = None,
    **kwds: object,
) -> Generator[_Float2D]: ...
@overload  # sparse distances
def pairwise_distances_chunked(
    X: Sparse,
    Y: onp.ToFloat2D | Sparse | None = None,
    *,
    reduce_func: None = None,
    metric: Literal["precomputed"],
    n_jobs: Int | None = None,
    working_memory: Float | None = None,
    **kwds: object,
) -> Generator[_CSR]: ...
@overload  # samples of any kind, with a function
def pairwise_distances_chunked(
    X: _ToSamples,
    Y: _ToSamples | None = None,
    *,
    reduce_func: None = None,
    metric: _MetricFunc,
    n_jobs: Int | None = None,
    working_memory: Float | None = None,
    **kwds: object,
) -> Generator[_Float2D]: ...
@overload  # what `reduce_func` returns
def pairwise_distances_chunked[ReducedT: _ToReduced](
    X: onp.ToFloat2D | Sparse,
    Y: onp.ToFloat2D | Sparse | None = None,
    *,
    reduce_func: Callable[[Any, int], ReducedT],
    metric: _Metric | _MetricFunc = "euclidean",
    n_jobs: Int | None = None,
    working_memory: Float | None = None,
    **kwds: object,
) -> Generator[ReducedT]: ...
@overload  # what `reduce_func` returns, for samples of any kind with a function
def pairwise_distances_chunked[ReducedT: _ToReduced](
    X: _ToSamples,
    Y: _ToSamples | None = None,
    *,
    reduce_func: Callable[[Any, int], ReducedT],
    metric: _MetricFunc,
    n_jobs: Int | None = None,
    working_memory: Float | None = None,
    **kwds: object,
) -> Generator[ReducedT]: ...

# NOTE: With `metric="precomputed"`, `X` holds the distances. It is checked and returned: a sparse one as a sparse matrix
# in the CSR format.
# NOTE: No overload takes every `X` with every metric. With one that does, mypy and ty return `Any` for an array of an
# unknown dtype, because it would match as well, with another result. Distances that are "an array or sparse" still work:
# the type-checkers try each kind on its own. Only three such unions in one call (`X`, `Y` and a `metric` that is one of
# several names) are too many for some of them.
# NOTE: With a function as the metric, the samples can be of any kind, e.g. a list of strings.
# NOTE: The `**kwds` are passed to the metric, e.g. the `p` of "minkowski".
@overload  # the features of the samples (default)
def pairwise_distances(
    X: onp.ToFloat2D | Sparse,
    Y: onp.ToFloat2D | Sparse | None = None,
    metric: _MetricName | _MetricFunc = "euclidean",
    *,
    n_jobs: Int | None = None,
    ensure_all_finite: Bool | Literal["allow-nan"] = True,
    **kwds: object,
) -> _Float2D: ...
@overload  # sparse distances (positional)
def pairwise_distances(
    X: Sparse,
    Y: onp.ToFloat2D | Sparse | None,
    metric: Literal["precomputed"],
    *,
    n_jobs: Int | None = None,
    ensure_all_finite: Bool | Literal["allow-nan"] = True,
    **kwds: object,
) -> _CSR: ...
@overload  # sparse distances (keyword)
def pairwise_distances(
    X: Sparse,
    Y: onp.ToFloat2D | Sparse | None = None,
    *,
    metric: Literal["precomputed"],
    n_jobs: Int | None = None,
    ensure_all_finite: Bool | Literal["allow-nan"] = True,
    **kwds: object,
) -> _CSR: ...
@overload  # an array, also of distances
def pairwise_distances(
    X: onp.ToFloat2D,
    Y: onp.ToFloat2D | Sparse | None = None,
    metric: _Metric | _MetricFunc = "euclidean",
    *,
    n_jobs: Int | None = None,
    ensure_all_finite: Bool | Literal["allow-nan"] = True,
    **kwds: object,
) -> _Float2D: ...
@overload  # samples of any kind, with a function (positional)
def pairwise_distances(
    X: _ToSamples,
    Y: _ToSamples | None,
    metric: _MetricFunc,
    *,
    n_jobs: Int | None = None,
    ensure_all_finite: Bool | Literal["allow-nan"] = True,
    **kwds: object,
) -> _Float2D: ...
@overload  # samples of any kind, with a function (keyword)
def pairwise_distances(
    X: _ToSamples,
    Y: _ToSamples | None = None,
    *,
    metric: _MetricFunc,
    n_jobs: Int | None = None,
    ensure_all_finite: Bool | Literal["allow-nan"] = True,
    **kwds: object,
) -> _Float2D: ...

PAIRWISE_BOOLEAN_FUNCTIONS: Final[list[str]] = ...
PAIRWISE_KERNEL_FUNCTIONS: Final[dict[str, Callable[..., _Float2D | _CSR]]] = ...

def kernel_metrics() -> dict[str, Callable[..., _Float2D | _CSR]]: ...

# The names of the parameters of each kernel
KERNEL_PARAMS: Final[dict[str, tuple[()] | frozenset[str]]] = ...

# NOTE: The overloads are those of `pairwise_distances`: with `metric="precomputed"`, `X` holds the values of the kernel.
# NOTE: The `**kwds` are passed to the kernel, e.g. `gamma`. With `filter_params=True`, those that the kernel does not have
# are left out.
# NOTE: With the keyword `dense_output=False`, the kernels "linear" and "cosine" return a sparse matrix for sparse data,
# which is not described here.
# TODO: `metric` can also be a kernel of `sklearn.gaussian_process.kernels`: add it once that module is stubbed
@overload  # the features of the samples (default)
def pairwise_kernels(
    X: onp.ToFloat2D | Sparse,
    Y: onp.ToFloat2D | Sparse | None = None,
    metric: _KernelName | _MetricFunc = "linear",
    *,
    filter_params: Bool = False,
    n_jobs: Int | None = None,
    **kwds: object,
) -> _Float2D: ...
@overload  # a sparse kernel matrix (positional)
def pairwise_kernels(
    X: Sparse,
    Y: onp.ToFloat2D | Sparse | None,
    metric: Literal["precomputed"],
    *,
    filter_params: Bool = False,
    n_jobs: Int | None = None,
    **kwds: object,
) -> _CSR: ...
@overload  # a sparse kernel matrix (keyword)
def pairwise_kernels(
    X: Sparse,
    Y: onp.ToFloat2D | Sparse | None = None,
    *,
    metric: Literal["precomputed"],
    filter_params: Bool = False,
    n_jobs: Int | None = None,
    **kwds: object,
) -> _CSR: ...
@overload  # an array, also a kernel matrix
def pairwise_kernels(
    X: onp.ToFloat2D,
    Y: onp.ToFloat2D | Sparse | None = None,
    metric: _Kernel | _MetricFunc = "linear",
    *,
    filter_params: Bool = False,
    n_jobs: Int | None = None,
    **kwds: object,
) -> _Float2D: ...
@overload  # samples of any kind, with a function (positional)
def pairwise_kernels(
    X: _ToSamples,
    Y: _ToSamples | None,
    metric: _MetricFunc,
    *,
    filter_params: Bool = False,
    n_jobs: Int | None = None,
    **kwds: object,
) -> _Float2D: ...
@overload  # samples of any kind, with a function (keyword)
def pairwise_kernels(
    X: _ToSamples,
    Y: _ToSamples | None = None,
    *,
    metric: _MetricFunc,
    filter_params: Bool = False,
    n_jobs: Int | None = None,
    **kwds: object,
) -> _Float2D: ...
