from collections.abc import Callable
from typing import Any, Concatenate, Protocol, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn.metrics import DistanceMetric
from sklearn.metrics._dist_metrics import (
    BOOL_METRICS,
    DEPRECATED_METRICS,
    METRIC_MAPPING32,
    METRIC_MAPPING64,
    BrayCurtisDistance32,
    BrayCurtisDistance64,
    CanberraDistance32,
    CanberraDistance64,
    ChebyshevDistance32,
    ChebyshevDistance64,
    DiceDistance32,
    DiceDistance64,
    DistanceMetric32,
    DistanceMetric64,
    EuclideanDistance32,
    EuclideanDistance64,
    HammingDistance32,
    HammingDistance64,
    HaversineDistance32,
    HaversineDistance64,
    JaccardDistance32,
    JaccardDistance64,
    KulsinskiDistance32,
    KulsinskiDistance64,
    MahalanobisDistance32,
    MahalanobisDistance64,
    ManhattanDistance32,
    ManhattanDistance64,
    MatchingDistance32,
    MatchingDistance64,
    MinkowskiDistance32,
    MinkowskiDistance64,
    PyFuncDistance32,
    PyFuncDistance64,
    RogersTanimotoDistance32,
    RogersTanimotoDistance64,
    RussellRaoDistance32,
    RussellRaoDistance64,
    SEuclideanDistance32,
    SEuclideanDistance64,
    SokalMichenerDistance32,
    SokalMichenerDistance64,
    SokalSneathDistance32,
    SokalSneathDistance64,
    get_valid_metric_ids,
    newObj,
)

type _Float64_2D = onp.Array2D[np.float64]
type _Float32_2D = onp.Array2D[np.float32]
type _Sample = onp.Array1D[np.float64]
type _MetricFunc = Callable[[_Sample, _Sample], onp.ToFloat] | Callable[Concatenate[_Sample, _Sample, ...], onp.ToFloat]
# what `__getstate__` returns
type _State = tuple[float, _Sample, _Float64_2D] | tuple[float, _Sample, _Float64_2D, _MetricFunc, dict[str, Any]]

# a function that needs a keyword argument
class _Scaled(Protocol):
    def __call__(self, x: _Sample, y: _Sample, /, *, scale: float) -> float: ...

# the samples: 2 features, in rows
X: onp.Array2D[np.float64]
X_f32: onp.Array2D[np.float32]
X_int: onp.Array2D[np.int64]
X_bool: onp.Array2D[np.bool]
X_list: list[list[float]]
X_text: list[list[str]]
X_csr: sp.csr_matrix[np.float64]
X_csr_array: sp.csr_array[np.float64]
X_coo: sp.coo_matrix[np.float64]
# one sample, which also serves as the weight or the variance of each feature
x: onp.Array1D[np.float64]
x_f32: onp.Array1D[np.float32]
x_int: onp.Array1D[np.int64]
x_bool: onp.Array1D[np.bool]
x_list: list[float]
# a covariance matrix of the features
V: onp.Array2D[np.float64]
V_f32: onp.Array2D[np.float32]
V_int: onp.Array2D[np.int64]
V_bool: onp.Array2D[np.bool]
V_list: list[list[float]]
# functions for a distance of one's own
manhattan: Callable[[_Sample, _Sample], float]
hamming: Callable[[_Sample, _Sample], int]
chebyshev_f32: Callable[[_Sample, _Sample], np.float32]
scaled: _Scaled
# functions that cannot be used as a distance: with one sample, or with a text as the result
norm: Callable[[_Sample], float]
describe: Callable[[_Sample, _Sample], str]
# metric objects
metric64: DistanceMetric64
metric32: DistanceMetric32
# an identifier that is only known to be a `str`, and something of an unknown type
name: str
unknown: Any

###
# `DistanceMetric.get_metric` returns a metric for `float64` data, unless `dtype` is `np.float32`.

# every identifier of a metric that takes no arguments
assert_type(DistanceMetric.get_metric("euclidean"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("l2"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("manhattan"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("cityblock"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("l1"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("chebyshev"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("infinity"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("hamming"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("canberra"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("braycurtis"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("jaccard"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("dice"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("rogerstanimoto"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("russellrao"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("sokalmichener"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("sokalsneath"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("haversine"), DistanceMetric64)
assert_type(DistanceMetric.get_metric(metric="euclidean"), DistanceMetric64)
# `dtype` is the type, or the dtype of an array
assert_type(DistanceMetric.get_metric("euclidean", np.float64), DistanceMetric64)
assert_type(DistanceMetric.get_metric("euclidean", dtype=np.float64), DistanceMetric64)
assert_type(DistanceMetric.get_metric("euclidean", X.dtype), DistanceMetric64)
assert_type(DistanceMetric.get_metric(metric="haversine", dtype=X.dtype), DistanceMetric64)
assert_type(DistanceMetric.get_metric("euclidean", np.float32), DistanceMetric32)
assert_type(DistanceMetric.get_metric("euclidean", dtype=np.float32), DistanceMetric32)
assert_type(DistanceMetric.get_metric("euclidean", X_f32.dtype), DistanceMetric32)
assert_type(DistanceMetric.get_metric(metric="haversine", dtype=X_f32.dtype), DistanceMetric32)
assert_type(DistanceMetric.get_metric("l1", np.float32), DistanceMetric32)
assert_type(DistanceMetric.get_metric("sokalsneath", dtype=np.float32), DistanceMetric32)

# an unknown identifier, or one that is only known to be a `str`
DistanceMetric.get_metric("cosine")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("sqeuclidean")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("precomputed")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("wminkowski")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("kulsinski")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("matching")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("Euclidean")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("EuclideanDistance")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("cosine", np.float32)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(name)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(name, np.float32)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(dtype=np.float32)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# an argument that these metrics do not have
DistanceMetric.get_metric("euclidean", p=2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("euclidean", w=x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("chebyshev", V=x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("haversine", func=manhattan)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("euclidean", V=V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("euclidean", VI=V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("euclidean", np.float32, p=2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("haversine", dtype=np.float32, V=x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("euclidean", np.float32, V=V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("euclidean", np.float32, VI=V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("euclidean", np.float64, np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# another dtype, or the name of one
DistanceMetric.get_metric("euclidean", "float64")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("euclidean", dtype="float32")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("euclidean", dtype=float)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("euclidean", dtype=np.float16)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("euclidean", dtype=np.int64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("euclidean", dtype=X_int.dtype)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("euclidean", dtype=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The Minkowski distance takes `p` and the weights `w`.

assert_type(DistanceMetric.get_metric("minkowski"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("p"), DistanceMetric64)
assert_type(DistanceMetric.get_metric("minkowski", p=3), DistanceMetric64)
assert_type(DistanceMetric.get_metric("minkowski", p=0.5), DistanceMetric64)
assert_type(DistanceMetric.get_metric("minkowski", p=np.float32(1.5)), DistanceMetric64)
assert_type(DistanceMetric.get_metric("minkowski", p=np.int64(3)), DistanceMetric64)
assert_type(DistanceMetric.get_metric("minkowski", w=x_list), DistanceMetric64)
assert_type(DistanceMetric.get_metric("minkowski", p=3, w=x), DistanceMetric64)
assert_type(DistanceMetric.get_metric("minkowski", p=3, w=x_int), DistanceMetric64)
assert_type(DistanceMetric.get_metric("minkowski", p=3, w=None), DistanceMetric64)
assert_type(DistanceMetric.get_metric("minkowski", np.float64, p=3), DistanceMetric64)
assert_type(DistanceMetric.get_metric("p", dtype=X.dtype, p=3, w=x_list), DistanceMetric64)
assert_type(DistanceMetric.get_metric("minkowski", np.float32), DistanceMetric32)
assert_type(DistanceMetric.get_metric("p", dtype=np.float32), DistanceMetric32)
assert_type(DistanceMetric.get_metric("minkowski", np.float32, p=3), DistanceMetric32)
assert_type(DistanceMetric.get_metric("minkowski", np.float32, p=0.5), DistanceMetric32)
assert_type(DistanceMetric.get_metric("minkowski", np.float32, p=np.float32(1.5)), DistanceMetric32)
assert_type(DistanceMetric.get_metric("minkowski", np.float32, p=np.int64(3)), DistanceMetric32)
assert_type(DistanceMetric.get_metric("minkowski", np.float32, w=x_list), DistanceMetric32)
assert_type(DistanceMetric.get_metric("minkowski", dtype=np.float32, p=3, w=x), DistanceMetric32)
assert_type(DistanceMetric.get_metric("minkowski", dtype=np.float32, p=3, w=x_int), DistanceMetric32)
assert_type(DistanceMetric.get_metric("p", dtype=X_f32.dtype, p=3, w=None), DistanceMetric32)

# `p` is a number
DistanceMetric.get_metric("minkowski", p="3")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("minkowski", p=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("minkowski", p=x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("minkowski", np.float32, p="3")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("minkowski", np.float32, p=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# `p` and `w` are keyword arguments
DistanceMetric.get_metric("minkowski", 3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("minkowski", np.float32, 3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("minkowski", np.float64, 3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# the weights have one dimension
DistanceMetric.get_metric("minkowski", w=X_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("minkowski", w=2.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("minkowski", w=X_text)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("minkowski", np.float32, w=X_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("minkowski", np.float32, w=2.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the arguments of another metric
DistanceMetric.get_metric("minkowski", V=x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("minkowski", np.float32, func=manhattan)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The standardized Euclidean distance needs the variance `V` of each feature.

assert_type(DistanceMetric.get_metric("seuclidean", V=x_list), DistanceMetric64)
assert_type(DistanceMetric.get_metric("seuclidean", V=x), DistanceMetric64)
assert_type(DistanceMetric.get_metric("seuclidean", V=x_f32), DistanceMetric64)
assert_type(DistanceMetric.get_metric("seuclidean", np.float64, V=x_int), DistanceMetric64)
assert_type(DistanceMetric.get_metric("seuclidean", np.float32, V=x_list), DistanceMetric32)
assert_type(DistanceMetric.get_metric("seuclidean", np.float32, V=x), DistanceMetric32)
assert_type(DistanceMetric.get_metric("seuclidean", dtype=np.float32, V=x_f32), DistanceMetric32)
assert_type(DistanceMetric.get_metric("seuclidean", dtype=X_f32.dtype, V=x_int), DistanceMetric32)

# `V` is missing, or does not have one dimension
DistanceMetric.get_metric("seuclidean")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("seuclidean", V=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("seuclidean", V=X_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("seuclidean", V=2.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("seuclidean", np.float32)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("seuclidean", np.float32, V=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("seuclidean", np.float32, V=X_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("seuclidean", np.float32, V=2.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# `V` is a keyword argument
DistanceMetric.get_metric("seuclidean", x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("seuclidean", np.float32, x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# the arguments of another metric
DistanceMetric.get_metric("seuclidean", V=x, p=2)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("seuclidean", np.float32, V=x, VI=V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# The Mahalanobis distance needs a covariance matrix `V`, or its inverse `VI`.

assert_type(DistanceMetric.get_metric("mahalanobis", V=V), DistanceMetric64)
assert_type(DistanceMetric.get_metric("mahalanobis", V=V_list), DistanceMetric64)
assert_type(DistanceMetric.get_metric("mahalanobis", V=V_f32, VI=None), DistanceMetric64)
assert_type(DistanceMetric.get_metric("mahalanobis", np.float64, V=V_int), DistanceMetric64)
assert_type(DistanceMetric.get_metric("mahalanobis", VI=V), DistanceMetric64)
assert_type(DistanceMetric.get_metric("mahalanobis", VI=V_f32), DistanceMetric64)
assert_type(DistanceMetric.get_metric("mahalanobis", VI=V_int), DistanceMetric64)
assert_type(DistanceMetric.get_metric("mahalanobis", VI=V_bool), DistanceMetric64)
assert_type(DistanceMetric.get_metric("mahalanobis", V=None, VI=V), DistanceMetric64)
assert_type(DistanceMetric.get_metric("mahalanobis", np.float64, V=V_list, VI=V), DistanceMetric64)
assert_type(DistanceMetric.get_metric("mahalanobis", np.float32, V=V), DistanceMetric32)
assert_type(DistanceMetric.get_metric("mahalanobis", np.float32, V=V_list), DistanceMetric32)
assert_type(DistanceMetric.get_metric("mahalanobis", np.float32, V=V_f32, VI=None), DistanceMetric32)
assert_type(DistanceMetric.get_metric("mahalanobis", dtype=np.float32, V=V_int), DistanceMetric32)
assert_type(DistanceMetric.get_metric("mahalanobis", np.float32, VI=V), DistanceMetric32)
assert_type(DistanceMetric.get_metric("mahalanobis", np.float32, VI=V_f32), DistanceMetric32)
assert_type(DistanceMetric.get_metric("mahalanobis", np.float32, VI=V_int), DistanceMetric32)
assert_type(DistanceMetric.get_metric("mahalanobis", np.float32, VI=V_bool), DistanceMetric32)
assert_type(DistanceMetric.get_metric("mahalanobis", dtype=np.float32, V=None, VI=V), DistanceMetric32)
assert_type(DistanceMetric.get_metric("mahalanobis", dtype=X_f32.dtype, V=V_list, VI=V), DistanceMetric32)

# both are missing
DistanceMetric.get_metric("mahalanobis")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", V=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", VI=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", V=None, VI=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", np.float32)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", np.float32, V=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", np.float32, VI=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# `V` has two dimensions, and is not sparse
DistanceMetric.get_metric("mahalanobis", V=x_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", V=X_csr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", np.float32, V=x_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", np.float32, V=X_csr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# `VI` is an array with two dimensions: a list of lists is not converted
DistanceMetric.get_metric("mahalanobis", VI=V_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", VI=x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", VI=X_csr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", np.float32, VI=V_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", np.float32, VI=x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# they are keyword arguments
DistanceMetric.get_metric("mahalanobis", V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", np.float32, V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", np.float64, V_list, VI=V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", np.float32, V_list, VI=V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# the arguments of another metric
DistanceMetric.get_metric("mahalanobis", V=V, p=2)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", VI=V, w=x)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", np.float32, V=V, p=2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("mahalanobis", np.float32, VI=V, w=x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# A function of one's own is passed as `func` to "pyfunc", or as the metric itself. The keyword arguments that are left
# are passed to the function.

assert_type(DistanceMetric.get_metric("pyfunc", func=manhattan), DistanceMetric64)
assert_type(DistanceMetric.get_metric("pyfunc", func=hamming), DistanceMetric64)
assert_type(DistanceMetric.get_metric("pyfunc", func=chebyshev_f32), DistanceMetric64)
assert_type(DistanceMetric.get_metric("pyfunc", func=scaled, scale=2.0), DistanceMetric64)
assert_type(DistanceMetric.get_metric("pyfunc", np.float64, func=manhattan), DistanceMetric64)
assert_type(DistanceMetric.get_metric("pyfunc", np.float32, func=manhattan), DistanceMetric32)
assert_type(DistanceMetric.get_metric("pyfunc", np.float32, func=hamming), DistanceMetric32)
assert_type(DistanceMetric.get_metric("pyfunc", np.float32, func=chebyshev_f32), DistanceMetric32)
assert_type(DistanceMetric.get_metric("pyfunc", dtype=np.float32, func=scaled, scale=2.0), DistanceMetric32)
assert_type(DistanceMetric.get_metric(manhattan), DistanceMetric64)
assert_type(DistanceMetric.get_metric(hamming), DistanceMetric64)
assert_type(DistanceMetric.get_metric(chebyshev_f32), DistanceMetric64)
assert_type(DistanceMetric.get_metric(scaled, scale=2.0), DistanceMetric64)
assert_type(DistanceMetric.get_metric(manhattan, np.float64), DistanceMetric64)
assert_type(DistanceMetric.get_metric(manhattan, np.float32), DistanceMetric32)
assert_type(DistanceMetric.get_metric(hamming, np.float32), DistanceMetric32)
assert_type(DistanceMetric.get_metric(chebyshev_f32, dtype=np.float32), DistanceMetric32)
assert_type(DistanceMetric.get_metric(scaled, dtype=np.float32, scale=2.0), DistanceMetric32)
# a lambda (mypy reports one where a function is declared with `Concatenate[..., ...]` alone)
assert_type(DistanceMetric.get_metric("pyfunc", func=lambda a, b: 1.0), DistanceMetric64)
assert_type(DistanceMetric.get_metric("pyfunc", func=lambda a, b: float(np.abs(a - b).sum())), DistanceMetric64)
assert_type(DistanceMetric.get_metric("pyfunc", np.float32, func=lambda a, b: 1.0), DistanceMetric32)
assert_type(DistanceMetric.get_metric(lambda a, b: 1.0), DistanceMetric64)
assert_type(DistanceMetric.get_metric(lambda a, b: float(np.abs(a - b).sum())), DistanceMetric64)
assert_type(DistanceMetric.get_metric(lambda a, b: 1.0, np.float32), DistanceMetric32)

# `func` is missing
DistanceMetric.get_metric("pyfunc")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("pyfunc", np.float32)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("pyfunc", scale=2.0)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# it is a keyword argument
DistanceMetric.get_metric("pyfunc", manhattan)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("pyfunc", np.float32, manhattan)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
# not a function of two samples that returns a number
DistanceMetric.get_metric("pyfunc", func=3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("pyfunc", func=norm)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("pyfunc", func=describe)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("pyfunc", np.float32, func=3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("pyfunc", np.float32, func=norm)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("pyfunc", np.float32, func=describe)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(norm)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(describe)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(norm, np.float32)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(describe, np.float32)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("pyfunc", func=lambda a: 1.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload, implicit-any-lambda]
DistanceMetric.get_metric("pyfunc", func=lambda a, b: "far")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload, implicit-any-lambda]
DistanceMetric.get_metric("pyfunc", np.float32, func=lambda a: 1.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload, implicit-any-lambda]
DistanceMetric.get_metric(lambda a: 1.0)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload, implicit-any-lambda]
DistanceMetric.get_metric(lambda a, b: "far")  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload, implicit-any-lambda]
DistanceMetric.get_metric(lambda a: 1.0, np.float32)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload, implicit-any-lambda]
# a class of the module is taken for a function
DistanceMetric.get_metric(EuclideanDistance64)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(MinkowskiDistance64, p=3)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(EuclideanDistance32, np.float32)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric("pyfunc", func=EuclideanDistance64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# A metric object is returned as it is, so that its precision has to be the one of `dtype`.

assert_type(DistanceMetric.get_metric(metric64), DistanceMetric64)
assert_type(DistanceMetric.get_metric(metric64, np.float64), DistanceMetric64)
assert_type(DistanceMetric.get_metric(EuclideanDistance64(), dtype=X.dtype), DistanceMetric64)
assert_type(DistanceMetric.get_metric(metric32, np.float32), DistanceMetric32)
assert_type(DistanceMetric.get_metric(metric32, dtype=np.float32), DistanceMetric32)
assert_type(DistanceMetric.get_metric(EuclideanDistance32(), dtype=X_f32.dtype), DistanceMetric32)

DistanceMetric.get_metric(metric32)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(metric32, np.float64)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(metric64, np.float32)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(EuclideanDistance32())  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(EuclideanDistance64(), dtype=np.float32)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# `DistanceMetric` itself is not a metric
DistanceMetric.get_metric(DistanceMetric())  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric.get_metric(DistanceMetric(), np.float32)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

# a metric of an unknown type gives a metric for `float64` data, as nothing says otherwise
assert_type(DistanceMetric.get_metric(unknown), DistanceMetric64)
assert_type(DistanceMetric.get_metric(unknown, np.float32), DistanceMetric32)

###
# `DistanceMetric64.get_metric` and `DistanceMetric32.get_metric` take the same metrics, but no `dtype`.

assert_type(DistanceMetric64.get_metric("euclidean"), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("haversine"), DistanceMetric64)
assert_type(DistanceMetric64.get_metric(metric="l1"), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("minkowski"), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("p", p=3), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("minkowski", p=0.5, w=x_list), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("minkowski", p=np.float32(1.5), w=x), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("minkowski", p=np.int64(3), w=x_int), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("minkowski", p=3, w=None), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("seuclidean", V=x_list), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("seuclidean", V=x), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("mahalanobis", V=V), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("mahalanobis", V=V_list, VI=None), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("mahalanobis", VI=V), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("mahalanobis", VI=V_f32), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("mahalanobis", V=None, VI=V_int), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("mahalanobis", V=V_list, VI=V_bool), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("pyfunc", func=manhattan), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("pyfunc", func=hamming), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("pyfunc", func=chebyshev_f32), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("pyfunc", func=scaled, scale=2.0), DistanceMetric64)
assert_type(DistanceMetric64.get_metric(manhattan), DistanceMetric64)
assert_type(DistanceMetric64.get_metric("pyfunc", func=lambda a, b: 1.0), DistanceMetric64)
assert_type(DistanceMetric64.get_metric(lambda a, b: 1.0), DistanceMetric64)
assert_type(DistanceMetric64.get_metric(hamming), DistanceMetric64)
assert_type(DistanceMetric64.get_metric(chebyshev_f32), DistanceMetric64)
assert_type(DistanceMetric64.get_metric(scaled, scale=2.0), DistanceMetric64)
assert_type(DistanceMetric64.get_metric(metric64), DistanceMetric64)
assert_type(DistanceMetric64.get_metric(unknown), DistanceMetric64)
# also when it is called on a subclass or on a metric object
assert_type(EuclideanDistance64.get_metric("manhattan"), DistanceMetric64)
assert_type(metric64.get_metric("manhattan"), DistanceMetric64)

DistanceMetric64.get_metric("euclidean", np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("euclidean", dtype=np.float64)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("cosine")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric(name)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("euclidean", p=2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("euclidean", V=V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("euclidean", VI=V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("haversine", func=manhattan)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("minkowski", p="3")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("minkowski", p=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("minkowski", 3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("minkowski", w=X_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("minkowski", w=2.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("minkowski", V=x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("seuclidean")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("seuclidean", V=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("seuclidean", V=X_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("seuclidean", x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("seuclidean", V=x, p=2)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("mahalanobis")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("mahalanobis", V=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("mahalanobis", VI=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("mahalanobis", V=x_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("mahalanobis", V=X_csr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("mahalanobis", VI=V_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("mahalanobis", VI=x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("mahalanobis", V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("mahalanobis", V_list, VI=V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("mahalanobis", V=V, p=2)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("mahalanobis", VI=V, w=x)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("pyfunc")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("pyfunc", scale=2.0)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("pyfunc", manhattan)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("pyfunc", func=3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("pyfunc", func=norm)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric("pyfunc", func=describe)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric(norm)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric(describe)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric(EuclideanDistance64)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric(metric32)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric64.get_metric(DistanceMetric())  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

assert_type(DistanceMetric32.get_metric("euclidean"), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("haversine"), DistanceMetric32)
assert_type(DistanceMetric32.get_metric(metric="l1"), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("minkowski"), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("p", p=3), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("minkowski", p=0.5, w=x_list), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("minkowski", p=np.float32(1.5), w=x), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("minkowski", p=np.int64(3), w=x_int), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("minkowski", p=3, w=None), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("seuclidean", V=x_list), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("seuclidean", V=x), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("mahalanobis", V=V), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("mahalanobis", V=V_list, VI=None), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("mahalanobis", VI=V), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("mahalanobis", VI=V_f32), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("mahalanobis", V=None, VI=V_int), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("mahalanobis", V=V_list, VI=V_bool), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("pyfunc", func=manhattan), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("pyfunc", func=hamming), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("pyfunc", func=chebyshev_f32), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("pyfunc", func=scaled, scale=2.0), DistanceMetric32)
assert_type(DistanceMetric32.get_metric(manhattan), DistanceMetric32)
assert_type(DistanceMetric32.get_metric("pyfunc", func=lambda a, b: 1.0), DistanceMetric32)
assert_type(DistanceMetric32.get_metric(lambda a, b: 1.0), DistanceMetric32)
assert_type(DistanceMetric32.get_metric(hamming), DistanceMetric32)
assert_type(DistanceMetric32.get_metric(chebyshev_f32), DistanceMetric32)
assert_type(DistanceMetric32.get_metric(scaled, scale=2.0), DistanceMetric32)
assert_type(DistanceMetric32.get_metric(metric32), DistanceMetric32)
assert_type(DistanceMetric32.get_metric(unknown), DistanceMetric32)
assert_type(EuclideanDistance32.get_metric("manhattan"), DistanceMetric32)
assert_type(metric32.get_metric("manhattan"), DistanceMetric32)

DistanceMetric32.get_metric("euclidean", np.float32)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("euclidean", dtype=np.float32)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("cosine")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric(name)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("euclidean", p=2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("euclidean", V=V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("euclidean", VI=V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("haversine", func=manhattan)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("minkowski", p="3")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("minkowski", p=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("minkowski", 3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("minkowski", w=X_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("minkowski", w=2.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("minkowski", V=x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("seuclidean")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("seuclidean", V=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("seuclidean", V=X_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("seuclidean", x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("seuclidean", V=x, p=2)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("mahalanobis")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("mahalanobis", V=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("mahalanobis", VI=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("mahalanobis", V=x_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("mahalanobis", V=X_csr)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("mahalanobis", VI=V_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("mahalanobis", VI=x)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("mahalanobis", V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("mahalanobis", V_list, VI=V)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("mahalanobis", V=V, p=2)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("mahalanobis", VI=V, w=x)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("pyfunc")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("pyfunc", scale=2.0)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("pyfunc", manhattan)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("pyfunc", func=3)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("pyfunc", func=norm)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric("pyfunc", func=describe)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric(norm)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric(describe)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric(EuclideanDistance32)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric(metric64)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
DistanceMetric32.get_metric(DistanceMetric())  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# `pairwise` returns the distances between the samples of `X`, or between those of `X` and those of `Y`: as `float64`
# for a `DistanceMetric64`, and as `float32` for a `DistanceMetric32`.

assert_type(DistanceMetric.get_metric("euclidean").pairwise(X), _Float64_2D)
assert_type(DistanceMetric.get_metric("euclidean", np.float32).pairwise(X), _Float32_2D)
assert_type(metric64.pairwise(X), _Float64_2D)
assert_type(metric64.pairwise(X_f32), _Float64_2D)
assert_type(metric64.pairwise(X_int), _Float64_2D)
assert_type(metric64.pairwise(X_bool), _Float64_2D)
assert_type(metric64.pairwise(X_list), _Float64_2D)
assert_type(metric64.pairwise(X_csr), _Float64_2D)
assert_type(metric64.pairwise(X_csr_array), _Float64_2D)
assert_type(metric64.pairwise(X_coo), _Float64_2D)
assert_type(metric64.pairwise(X, X_f32), _Float64_2D)
assert_type(metric64.pairwise(X_list, X_int), _Float64_2D)
assert_type(metric64.pairwise(X, Y=X_list), _Float64_2D)
assert_type(metric64.pairwise(X, X_csr), _Float64_2D)
assert_type(metric64.pairwise(X_csr, X_csr_array), _Float64_2D)
assert_type(metric64.pairwise(X_coo, Y=X_bool), _Float64_2D)
assert_type(metric64.pairwise(X, None), _Float64_2D)
assert_type(metric64.pairwise(X=X_list, Y=None), _Float64_2D)
assert_type(metric32.pairwise(X), _Float32_2D)
assert_type(metric32.pairwise(X_f32), _Float32_2D)
assert_type(metric32.pairwise(X_int), _Float32_2D)
assert_type(metric32.pairwise(X_bool), _Float32_2D)
assert_type(metric32.pairwise(X_list), _Float32_2D)
assert_type(metric32.pairwise(X_csr), _Float32_2D)
assert_type(metric32.pairwise(X_csr_array), _Float32_2D)
assert_type(metric32.pairwise(X_coo), _Float32_2D)
assert_type(metric32.pairwise(X, X_f32), _Float32_2D)
assert_type(metric32.pairwise(X_list, X_int), _Float32_2D)
assert_type(metric32.pairwise(X, Y=X_list), _Float32_2D)
assert_type(metric32.pairwise(X, X_csr), _Float32_2D)
assert_type(metric32.pairwise(X_csr, X_csr_array), _Float32_2D)
assert_type(metric32.pairwise(X_coo, Y=X_bool), _Float32_2D)
assert_type(metric32.pairwise(X, None), _Float32_2D)
assert_type(metric32.pairwise(X=X_list, Y=None), _Float32_2D)

# the samples are numbers in two dimensions
metric64.pairwise()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
metric64.pairwise(x_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64.pairwise(X_text)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64.pairwise(2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64.pairwise(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64.pairwise(X, x_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64.pairwise(X, X_text)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64.pairwise(X, 2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64.pairwise(X, X, X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
metric64.pairwise(X, Z=X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
metric32.pairwise()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
metric32.pairwise(x_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32.pairwise(X_text)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32.pairwise(2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32.pairwise(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32.pairwise(X, x_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32.pairwise(X, X_text)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32.pairwise(X, 2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32.pairwise(X, X, X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
metric32.pairwise(X, Z=X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
# `DistanceMetric` itself does not have this method
DistanceMetric().pairwise(X)  # type: ignore[attr-defined]  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # pyrefly: ignore[missing-attribute]

###
# `rdist_to_dist` and `dist_to_rdist` convert between the distance and a value that sorts in the same way but is
# cheaper to compute, e.g. the squared distance. They take a number or an array, and return the same kind of thing.

assert_type(metric64.rdist_to_dist(4.0), float)
assert_type(metric64.rdist_to_dist(4), float)
assert_type(metric64.rdist_to_dist(rdist=4.0), float)
assert_type(metric64.rdist_to_dist(np.float64(4.0)), np.float64)
assert_type(metric64.rdist_to_dist(np.float32(4.0)), np.float32)
assert_type(metric64.rdist_to_dist(np.int64(4)), npc.floating | npc.integer)
assert_type(metric64.rdist_to_dist(x), onp.Array1D[np.float64])
assert_type(metric64.rdist_to_dist(X_f32), onp.Array2D[np.float32])
assert_type(metric64.rdist_to_dist(x_int), onp.Array1D[npc.floating | npc.integer])
assert_type(metric64.rdist_to_dist(rdist=X_int), onp.Array2D[npc.floating | npc.integer])
assert_type(metric64.dist_to_rdist(2.0), float)
assert_type(metric64.dist_to_rdist(2), float)
assert_type(metric64.dist_to_rdist(dist=2.0), float)
assert_type(metric64.dist_to_rdist(np.float64(2.0)), np.float64)
assert_type(metric64.dist_to_rdist(np.float32(2.0)), np.float32)
assert_type(metric64.dist_to_rdist(np.int64(2)), npc.floating | npc.integer)
assert_type(metric64.dist_to_rdist(x), onp.Array1D[np.float64])
assert_type(metric64.dist_to_rdist(X_f32), onp.Array2D[np.float32])
assert_type(metric64.dist_to_rdist(x_int), onp.Array1D[npc.floating | npc.integer])
assert_type(metric64.dist_to_rdist(dist=X_int), onp.Array2D[npc.floating | npc.integer])
assert_type(metric32.rdist_to_dist(4.0), float)
assert_type(metric32.rdist_to_dist(4), float)
assert_type(metric32.rdist_to_dist(rdist=4.0), float)
assert_type(metric32.rdist_to_dist(np.float64(4.0)), np.float64)
assert_type(metric32.rdist_to_dist(np.float32(4.0)), np.float32)
assert_type(metric32.rdist_to_dist(np.int64(4)), npc.floating | npc.integer)
assert_type(metric32.rdist_to_dist(x), onp.Array1D[np.float64])
assert_type(metric32.rdist_to_dist(X_f32), onp.Array2D[np.float32])
assert_type(metric32.rdist_to_dist(x_int), onp.Array1D[npc.floating | npc.integer])
assert_type(metric32.rdist_to_dist(rdist=X_int), onp.Array2D[npc.floating | npc.integer])
assert_type(metric32.dist_to_rdist(2.0), float)
assert_type(metric32.dist_to_rdist(2), float)
assert_type(metric32.dist_to_rdist(dist=2.0), float)
assert_type(metric32.dist_to_rdist(np.float64(2.0)), np.float64)
assert_type(metric32.dist_to_rdist(np.float32(2.0)), np.float32)
assert_type(metric32.dist_to_rdist(np.int64(2)), npc.floating | npc.integer)
assert_type(metric32.dist_to_rdist(x), onp.Array1D[np.float64])
assert_type(metric32.dist_to_rdist(X_f32), onp.Array2D[np.float32])
assert_type(metric32.dist_to_rdist(x_int), onp.Array1D[npc.floating | npc.integer])
assert_type(metric32.dist_to_rdist(dist=X_int), onp.Array2D[npc.floating | npc.integer])

# a list is not converted, and booleans are not distances
metric64.rdist_to_dist()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
metric64.rdist_to_dist("4")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric64.rdist_to_dist(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric64.rdist_to_dist(x_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric64.rdist_to_dist(x_bool)  # type: ignore[type-var]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric64.rdist_to_dist(4.0, 4.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
metric64.rdist_to_dist(dist=4.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
metric64.dist_to_rdist()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
metric64.dist_to_rdist("2")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric64.dist_to_rdist(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric64.dist_to_rdist(x_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric64.dist_to_rdist(x_bool)  # type: ignore[type-var]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric64.dist_to_rdist(2.0, 2.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
metric64.dist_to_rdist(rdist=2.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
metric32.rdist_to_dist()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
metric32.rdist_to_dist("4")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric32.rdist_to_dist(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric32.rdist_to_dist(x_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric32.rdist_to_dist(x_bool)  # type: ignore[type-var]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric32.rdist_to_dist(4.0, 4.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
metric32.rdist_to_dist(dist=4.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
metric32.dist_to_rdist()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
metric32.dist_to_rdist("2")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric32.dist_to_rdist(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric32.dist_to_rdist(x_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric32.dist_to_rdist(x_bool)  # type: ignore[type-var]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
metric32.dist_to_rdist(2.0, 2.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
metric32.dist_to_rdist(rdist=2.0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###
# The private methods that `pairwise` uses: one for each combination of dense and sparse data. Sparse data is in the CSR
# format here. Dense data can be a list, but next to sparse data the first argument has to be an array.

assert_type(metric64._pairwise_dense_dense(X, X), _Float64_2D)
assert_type(metric64._pairwise_dense_dense(X_list, X_f32), _Float64_2D)
assert_type(metric64._pairwise_dense_dense(X_int, X_list), _Float64_2D)
assert_type(metric64._pairwise_sparse_sparse(X_csr, X_csr), _Float64_2D)
assert_type(metric64._pairwise_sparse_sparse(X_csr_array, X_csr), _Float64_2D)
assert_type(metric64._pairwise_sparse_sparse(X_csr, X_csr_array), _Float64_2D)
assert_type(metric64._pairwise_sparse_dense(X_csr, X), _Float64_2D)
assert_type(metric64._pairwise_sparse_dense(X_csr_array, X_list), _Float64_2D)
assert_type(metric64._pairwise_sparse_dense(X_csr, X_int), _Float64_2D)
assert_type(metric64._pairwise_dense_sparse(X, X_csr), _Float64_2D)
assert_type(metric64._pairwise_dense_sparse(X_f32, X_csr_array), _Float64_2D)
assert_type(metric64._pairwise_dense_sparse(X_int, X_csr), _Float64_2D)
assert_type(metric64._pairwise_dense_sparse(X_bool, X_csr), _Float64_2D)
assert_type(metric32._pairwise_dense_dense(X, X), _Float32_2D)
assert_type(metric32._pairwise_dense_dense(X_list, X_f32), _Float32_2D)
assert_type(metric32._pairwise_dense_dense(X_int, X_list), _Float32_2D)
assert_type(metric32._pairwise_sparse_sparse(X_csr, X_csr), _Float32_2D)
assert_type(metric32._pairwise_sparse_sparse(X_csr_array, X_csr), _Float32_2D)
assert_type(metric32._pairwise_sparse_sparse(X_csr, X_csr_array), _Float32_2D)
assert_type(metric32._pairwise_sparse_dense(X_csr, X), _Float32_2D)
assert_type(metric32._pairwise_sparse_dense(X_csr_array, X_list), _Float32_2D)
assert_type(metric32._pairwise_sparse_dense(X_csr, X_int), _Float32_2D)
assert_type(metric32._pairwise_dense_sparse(X, X_csr), _Float32_2D)
assert_type(metric32._pairwise_dense_sparse(X_f32, X_csr_array), _Float32_2D)
assert_type(metric32._pairwise_dense_sparse(X_int, X_csr), _Float32_2D)
assert_type(metric32._pairwise_dense_sparse(X_bool, X_csr), _Float32_2D)

metric64._pairwise_dense_dense(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
metric64._pairwise_dense_dense(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_dense_dense(X, x_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_dense_dense(X_csr, X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_dense_dense(X, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_sparse_sparse(X, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_sparse_sparse(X_csr, X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_sparse_sparse(X_coo, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_sparse_sparse(X_csr, X_coo)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_sparse_dense(X, X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_sparse_dense(X_coo, X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_sparse_dense(X_csr, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_sparse_dense(X_csr, x_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_dense_sparse(X_list, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_dense_sparse(X_csr, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_dense_sparse(X, X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._pairwise_dense_sparse(X, X_coo)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_dense_dense(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
metric32._pairwise_dense_dense(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_dense_dense(X, x_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_dense_dense(X_csr, X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_dense_dense(X, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_sparse_sparse(X, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_sparse_sparse(X_csr, X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_sparse_sparse(X_coo, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_sparse_sparse(X_csr, X_coo)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_sparse_dense(X, X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_sparse_dense(X_coo, X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_sparse_dense(X_csr, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_sparse_dense(X_csr, x_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_dense_sparse(X_list, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_dense_sparse(X_csr, X_csr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_dense_sparse(X, X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._pairwise_dense_sparse(X, X_coo)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# `_validate_data` looks at the shape of the data, which has two dimensions
assert_type(metric64._validate_data(X), None)
assert_type(metric64._validate_data(X_f32), None)
assert_type(metric64._validate_data(X_csr), None)
assert_type(metric32._validate_data(X), None)
assert_type(metric32._validate_data(X_f32), None)
assert_type(metric32._validate_data(X_csr), None)

metric64._validate_data()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
metric64._validate_data(X_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64._validate_data(x)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._validate_data()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
metric32._validate_data(X_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32._validate_data(x)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# A metric can be pickled: `__reduce__` returns the function that creates an object of its class, and its state.

assert_type(metric64.__getstate__(), _State)
assert_type(metric64.__setstate__(metric64.__getstate__()), None)
assert_type(
    metric64.__reduce__(), tuple[Callable[[type[DistanceMetric64]], DistanceMetric64], tuple[type[DistanceMetric64]], _State]
)
assert_type(EuclideanDistance64().__reduce__()[1], tuple[type[EuclideanDistance64]])
assert_type(metric32.__getstate__(), _State)
assert_type(metric32.__setstate__(metric32.__getstate__()), None)
assert_type(
    metric32.__reduce__(), tuple[Callable[[type[DistanceMetric32]], DistanceMetric32], tuple[type[DistanceMetric32]], _State]
)
assert_type(EuclideanDistance32().__reduce__()[1], tuple[type[EuclideanDistance32]])

metric64.__getstate__(1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
metric64.__setstate__()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
metric64.__setstate__(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64.__setstate__(("2", x, V))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64.__setstate__((2.0, x_list, V))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64.__setstate__((2.0, x, V_list))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric64.__reduce__(1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
metric32.__getstate__(1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
metric32.__setstate__()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
metric32.__setstate__(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32.__setstate__(("2", x, V))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32.__setstate__((2.0, x_list, V))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32.__setstate__((2.0, x, V_list))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
metric32.__reduce__(1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

# the two methods that Cython generates to pickle a `DistanceMetric` itself, whose state is empty
assert_type(DistanceMetric().__reduce_cython__(), tuple[Any, ...])
assert_type(DistanceMetric().__setstate_cython__(()), None)
assert_type(metric64.__reduce_cython__(), tuple[Any, ...])
assert_type(metric32.__setstate_cython__(()), None)

DistanceMetric().__reduce_cython__(1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
DistanceMetric().__setstate_cython__()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
DistanceMetric().__setstate_cython__(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
DistanceMetric().__setstate_cython__([])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The classes of one precision add C fields to `DistanceMetric`. No class can inherit from two classes that have fields
# of their own, e.g. from a metric of each precision, or from a metric and from `int`.

class _TwoMetrics(EuclideanDistance64, ManhattanDistance64): ...
class _MetricAndMahalanobis(ManhattanDistance64, MahalanobisDistance64): ...  # only the second one has fields of its own
class _MetricAndInt(DistanceMetric, int): ...

# these raise a `TypeError` when the class is created
class _TwoPrecisions(EuclideanDistance64, EuclideanDistance32): ...  # type: ignore[misc]  # pyright: ignore[reportGeneralTypeIssues, reportIncompatibleMethodOverride]  # pyrefly: ignore[invalid-inheritance]
class _Metric64AndInt(DistanceMetric64, int): ...  # type: ignore[misc]  # pyright: ignore[reportGeneralTypeIssues]  # pyrefly: ignore[invalid-inheritance]
class _Metric32AndInt(DistanceMetric32, int): ...  # type: ignore[misc]  # pyright: ignore[reportGeneralTypeIssues]  # pyrefly: ignore[invalid-inheritance]

###
# The classes of the metrics for `float64` data. Most of them take no arguments.

assert_type(EuclideanDistance64().pairwise(X), _Float64_2D)
assert_type(ManhattanDistance64().pairwise(X), _Float64_2D)
assert_type(ChebyshevDistance64().pairwise(X), _Float64_2D)
assert_type(HammingDistance64().pairwise(X), _Float64_2D)
assert_type(CanberraDistance64().pairwise(X), _Float64_2D)
assert_type(BrayCurtisDistance64().pairwise(X), _Float64_2D)
assert_type(JaccardDistance64().pairwise(X), _Float64_2D)
assert_type(MatchingDistance64().pairwise(X), _Float64_2D)
assert_type(DiceDistance64().pairwise(X), _Float64_2D)
assert_type(KulsinskiDistance64().pairwise(X), _Float64_2D)
assert_type(RogersTanimotoDistance64().pairwise(X), _Float64_2D)
assert_type(RussellRaoDistance64().pairwise(X), _Float64_2D)
assert_type(SokalMichenerDistance64().pairwise(X), _Float64_2D)
assert_type(SokalSneathDistance64().pairwise(X), _Float64_2D)
assert_type(HaversineDistance64().pairwise(X), _Float64_2D)
# the variance of each feature
assert_type(SEuclideanDistance64(x_list).pairwise(X), _Float64_2D)
assert_type(SEuclideanDistance64(x).pairwise(X), _Float64_2D)
assert_type(SEuclideanDistance64(V=x_int).pairwise(X), _Float64_2D)
# `p`, and the weight of each feature
assert_type(MinkowskiDistance64(3).pairwise(X), _Float64_2D)
assert_type(MinkowskiDistance64(0.5, x_list).pairwise(X), _Float64_2D)
assert_type(MinkowskiDistance64(np.float32(1.5), x).pairwise(X), _Float64_2D)
assert_type(MinkowskiDistance64(np.int64(3), None).pairwise(X), _Float64_2D)
assert_type(MinkowskiDistance64(p=3, w=x_int).pairwise(X), _Float64_2D)
# a covariance matrix, or its inverse
assert_type(MahalanobisDistance64(V).pairwise(X), _Float64_2D)
assert_type(MahalanobisDistance64(V_list).pairwise(X), _Float64_2D)
assert_type(MahalanobisDistance64(V_f32, None).pairwise(X), _Float64_2D)
assert_type(MahalanobisDistance64(V=V_int, VI=None).pairwise(X), _Float64_2D)
assert_type(MahalanobisDistance64(None, V).pairwise(X), _Float64_2D)
assert_type(MahalanobisDistance64(V_list, V_f32).pairwise(X), _Float64_2D)
assert_type(MahalanobisDistance64(V, V_int).pairwise(X), _Float64_2D)
assert_type(MahalanobisDistance64(None, V_bool).pairwise(X), _Float64_2D)
assert_type(MahalanobisDistance64(VI=V).pairwise(X), _Float64_2D)
assert_type(MahalanobisDistance64(VI=V_f32).pairwise(X), _Float64_2D)
assert_type(MahalanobisDistance64(VI=V_int).pairwise(X), _Float64_2D)
assert_type(MahalanobisDistance64(VI=V_bool).pairwise(X), _Float64_2D)
assert_type(MahalanobisDistance64(V=None, VI=V_int).pairwise(X), _Float64_2D)
assert_type(MahalanobisDistance64(V_list, VI=V_bool).pairwise(X), _Float64_2D)
# a function, and its keyword arguments
assert_type(PyFuncDistance64(manhattan).pairwise(X), _Float64_2D)
assert_type(PyFuncDistance64(hamming).pairwise(X), _Float64_2D)
assert_type(PyFuncDistance64(chebyshev_f32).pairwise(X), _Float64_2D)
assert_type(PyFuncDistance64(func=scaled, scale=2.0).pairwise(X), _Float64_2D)
assert_type(PyFuncDistance64(lambda a, b: 1.0).pairwise(X), _Float64_2D)

EuclideanDistance64(2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
EuclideanDistance64(p=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
ManhattanDistance64(1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
ChebyshevDistance64(np.inf)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
HammingDistance64(1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
HaversineDistance64(V=x)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
SEuclideanDistance64()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
SEuclideanDistance64(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
SEuclideanDistance64(X_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
SEuclideanDistance64(2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
SEuclideanDistance64(x, x)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
MinkowskiDistance64()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
MinkowskiDistance64("3")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinkowskiDistance64(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinkowskiDistance64(3, X_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinkowskiDistance64(3, 2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinkowskiDistance64(3, x, x)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
MahalanobisDistance64()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
MahalanobisDistance64(None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MahalanobisDistance64(VI=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
MahalanobisDistance64(None, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
MahalanobisDistance64(x_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MahalanobisDistance64(X_csr)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MahalanobisDistance64(None, V_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
MahalanobisDistance64(V, x)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
MahalanobisDistance64(VI=V_list)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
MahalanobisDistance64(V, VI=x)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PyFuncDistance64()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
PyFuncDistance64(scale=2.0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
PyFuncDistance64(3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PyFuncDistance64(norm)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PyFuncDistance64(describe)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PyFuncDistance64(lambda a: 1.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PyFuncDistance64(EuclideanDistance64)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# NOTE: This raises a `NotImplementedError`, which a type-checker cannot know.
assert_type(DistanceMetric64(), DistanceMetric64)

###
# The classes of the metrics for `float32` data

assert_type(EuclideanDistance32().pairwise(X), _Float32_2D)
assert_type(ManhattanDistance32().pairwise(X), _Float32_2D)
assert_type(ChebyshevDistance32().pairwise(X), _Float32_2D)
assert_type(HammingDistance32().pairwise(X), _Float32_2D)
assert_type(CanberraDistance32().pairwise(X), _Float32_2D)
assert_type(BrayCurtisDistance32().pairwise(X), _Float32_2D)
assert_type(JaccardDistance32().pairwise(X), _Float32_2D)
assert_type(MatchingDistance32().pairwise(X), _Float32_2D)
assert_type(DiceDistance32().pairwise(X), _Float32_2D)
assert_type(KulsinskiDistance32().pairwise(X), _Float32_2D)
assert_type(RogersTanimotoDistance32().pairwise(X), _Float32_2D)
assert_type(RussellRaoDistance32().pairwise(X), _Float32_2D)
assert_type(SokalMichenerDistance32().pairwise(X), _Float32_2D)
assert_type(SokalSneathDistance32().pairwise(X), _Float32_2D)
assert_type(HaversineDistance32().pairwise(X), _Float32_2D)
assert_type(SEuclideanDistance32(x_list).pairwise(X), _Float32_2D)
assert_type(SEuclideanDistance32(x).pairwise(X), _Float32_2D)
assert_type(SEuclideanDistance32(V=x_int).pairwise(X), _Float32_2D)
assert_type(MinkowskiDistance32(3).pairwise(X), _Float32_2D)
assert_type(MinkowskiDistance32(0.5, x_list).pairwise(X), _Float32_2D)
assert_type(MinkowskiDistance32(np.float32(1.5), x).pairwise(X), _Float32_2D)
assert_type(MinkowskiDistance32(np.int64(3), None).pairwise(X), _Float32_2D)
assert_type(MinkowskiDistance32(p=3, w=x_int).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(V).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(V_list).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(V_f32, None).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(V=V_int, VI=None).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(None, V).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(V_list, V_f32).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(V, V_int).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(None, V_bool).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(VI=V).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(VI=V_f32).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(VI=V_int).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(VI=V_bool).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(V=None, VI=V_int).pairwise(X), _Float32_2D)
assert_type(MahalanobisDistance32(V_list, VI=V_bool).pairwise(X), _Float32_2D)
assert_type(PyFuncDistance32(manhattan).pairwise(X), _Float32_2D)
assert_type(PyFuncDistance32(hamming).pairwise(X), _Float32_2D)
assert_type(PyFuncDistance32(chebyshev_f32).pairwise(X), _Float32_2D)
assert_type(PyFuncDistance32(func=scaled, scale=2.0).pairwise(X), _Float32_2D)
assert_type(PyFuncDistance32(lambda a, b: 1.0).pairwise(X), _Float32_2D)

EuclideanDistance32(2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
EuclideanDistance32(p=2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
ManhattanDistance32(1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
ChebyshevDistance32(np.inf)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
HammingDistance32(1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
HaversineDistance32(V=x)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
SEuclideanDistance32()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
SEuclideanDistance32(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
SEuclideanDistance32(X_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
SEuclideanDistance32(2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
SEuclideanDistance32(x, x)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
MinkowskiDistance32()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
MinkowskiDistance32("3")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinkowskiDistance32(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinkowskiDistance32(3, X_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinkowskiDistance32(3, 2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MinkowskiDistance32(3, x, x)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
MahalanobisDistance32()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
MahalanobisDistance32(None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MahalanobisDistance32(VI=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
MahalanobisDistance32(None, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
MahalanobisDistance32(x_list)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MahalanobisDistance32(X_csr)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
MahalanobisDistance32(None, V_list)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
MahalanobisDistance32(V, x)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
MahalanobisDistance32(VI=V_list)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
MahalanobisDistance32(V, VI=x)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
PyFuncDistance32()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
PyFuncDistance32(scale=2.0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
PyFuncDistance32(3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PyFuncDistance32(norm)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PyFuncDistance32(describe)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PyFuncDistance32(lambda a: 1.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
PyFuncDistance32(EuclideanDistance32)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# NOTE: This raises a `NotImplementedError`, which a type-checker cannot know.
assert_type(DistanceMetric32(), DistanceMetric32)

###
# The names and the classes of the metrics

assert_type(BOOL_METRICS, list[str])
assert_type(DEPRECATED_METRICS, list[str])
assert_type(METRIC_MAPPING64, dict[str, type[DistanceMetric64]])
assert_type(METRIC_MAPPING32, dict[str, type[DistanceMetric32]])
assert_type(METRIC_MAPPING64["haversine"]().pairwise(X), _Float64_2D)
assert_type(METRIC_MAPPING32["haversine"]().pairwise(X), _Float32_2D)

# `get_valid_metric_ids` returns the identifiers of some classes, which are given as classes or by their names
assert_type(get_valid_metric_ids(["EuclideanDistance64", "ManhattanDistance64"]), list[str])
assert_type(get_valid_metric_ids([EuclideanDistance64, ManhattanDistance64]), list[str])
assert_type(get_valid_metric_ids([EuclideanDistance64, "ManhattanDistance64"]), list[str])
assert_type(get_valid_metric_ids(("EuclideanDistance64", "ManhattanDistance64")), list[str])
assert_type(get_valid_metric_ids({"EuclideanDistance64"}), list[str])
assert_type(get_valid_metric_ids(frozenset({EuclideanDistance64})), list[str])
assert_type(get_valid_metric_ids({"EuclideanDistance64": 1}), list[str])
assert_type(get_valid_metric_ids(L=[HaversineDistance64]), list[str])
# every class of the module is accepted, although only those for `float64` data have identifiers here
assert_type(get_valid_metric_ids([EuclideanDistance32, DistanceMetric32, DistanceMetric64, DistanceMetric]), list[str])

get_valid_metric_ids()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
get_valid_metric_ids(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
get_valid_metric_ids(3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
get_valid_metric_ids([3])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
get_valid_metric_ids([int])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
get_valid_metric_ids([metric64])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# an iterator can only be searched once
get_valid_metric_ids(iter(["EuclideanDistance64", "ManhattanDistance64"]))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# `newObj` creates an object of a class without calling its `__init__`
assert_type(newObj(EuclideanDistance64), EuclideanDistance64)
assert_type(newObj(MinkowskiDistance32), MinkowskiDistance32)
assert_type(newObj(DistanceMetric), DistanceMetric)
assert_type(newObj(obj=int), int)

newObj()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
newObj(metric64)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
newObj("euclidean")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
newObj(EuclideanDistance64, EuclideanDistance64)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
