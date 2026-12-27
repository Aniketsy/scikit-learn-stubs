from collections.abc import Callable, Collection
from typing import Any, Concatenate, Final, Literal, Protocol, Self, overload, override, type_check_only
from typing_extensions import disjoint_base

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Float, Sparse

###
# The metrics

# The identifiers of the metrics that take no arguments
type _MetricName = Literal[
    "euclidean",
    "l2",
    "manhattan",
    "cityblock",
    "l1",
    "chebyshev",
    "infinity",
    "hamming",
    "canberra",
    "braycurtis",
    "jaccard",
    "dice",
    "rogerstanimoto",
    "russellrao",
    "sokalmichener",
    "sokalsneath",
    "haversine",
]
# The identifiers of the Minkowski distance, which takes `p` and `w`
type _MinkowskiName = Literal["minkowski", "p"]
# A function for a distance of one's own. It is called with two samples, which are arrays with one dimension, and with
# the other keyword arguments that the metric was created with.
# NOTE: The second member says all of this. The first one is there for mypy, which reports a lambda that is passed where
# only the second one is expected ("Cannot infer type of lambda", or no matching overload).
type _MetricFunc = (
    Callable[[onp.Array1D[np.float64], onp.Array1D[np.float64]], onp.ToFloat]
    | Callable[Concatenate[onp.Array1D[np.float64], onp.Array1D[np.float64], ...], onp.ToFloat]
)

# The `dtype` of `DistanceMetric.get_metric`: the type `np.float64` or `np.float32`, or the dtype of an array of these.
# The names of these dtypes and the type `float` are not accepted.
type _ToFloat64DType = type[np.float64] | np.dtype[np.float64]
type _ToFloat32DType = type[np.float32] | np.dtype[np.float32]

###
# The data

# An array of numbers with two dimensions. A list of lists is not accepted where this is used.
type _Number2D = onp.Array2D[npc.floating | npc.integer | np.bool]
# A sparse matrix or a sparse array in the CSR format
type _CSR = sp.csr_matrix | sp.csr_array

# Anything with two dimensions that has a `shape`, e.g. an array or a sparse matrix
@type_check_only
class _HasShape2D(Protocol):
    @property
    def shape(self, /) -> tuple[int, int]: ...

# What `__getstate__` returns: the `p`, the vector and the matrix of the metric. A `PyFuncDistance` adds its function and
# the keyword arguments of that function.
type _State = tuple[float, onp.Array1D[np.float64], onp.Array2D[np.float64]]
type _PyFuncState = tuple[float, onp.Array1D[np.float64], onp.Array2D[np.float64], _MetricFunc, dict[str, Any]]

###

# NOTE: This creates an object of the class `obj` without calling its `__init__`. It is used to unpickle a metric.
def newObj[T](obj: type[T]) -> T: ...

BOOL_METRICS: Final[list[str]] = ...
DEPRECATED_METRICS: Final[list[str]] = ...

# NOTE: `L` holds classes of this module or their names, e.g. `[EuclideanDistance64, "ManhattanDistance64"]`. Only the
# `float64` classes have identifiers here. `L` is searched once for each of them, so that an iterator does not work.
def get_valid_metric_ids(L: Collection[str | type[DistanceMetric]]) -> list[str]: ...

# NOTE: `get_metric` returns a metric for `float64` data, or one for `float32` data if `dtype` says so. Those two have the
# methods, e.g. `pairwise`: this class only has `get_metric`.
# NOTE: The keyword arguments depend on the metric: `p` and `w` for "minkowski", `V` for "seuclidean", `V` or `VI` for
# "mahalanobis", and `func` for "pyfunc". The other identifiers take none. A function is called with the keyword
# arguments that are left.
# NOTE: A metric object is returned as it is, so that its precision has to match `dtype`. A class of this module is not
# accepted as the `metric`, although the docstring mentions a "class name": it is taken for a function.
# NOTE: mypy sees an overlap between the overloads for `float64` and those for `float32`, because of how numpy declares
# the precision of its floats. They do not overlap: `np.float32` is not accepted as `np.float64`, nor the other way round.
class DistanceMetric:
    @overload  # float64 (default), a metric without arguments
    @classmethod
    def get_metric(cls, /, metric: _MetricName, dtype: _ToFloat64DType = ...) -> DistanceMetric64: ...  # type: ignore[overload-overlap]
    @overload  # float64 (default), "minkowski"
    @classmethod
    def get_metric(  # type: ignore[overload-overlap]
        cls, /, metric: _MinkowskiName, dtype: _ToFloat64DType = ..., *, p: Float = 2, w: onp.ToFloat1D | None = None
    ) -> DistanceMetric64: ...
    @overload  # float64 (default), "seuclidean"
    @classmethod
    def get_metric(  # type: ignore[overload-overlap]
        cls, /, metric: Literal["seuclidean"], dtype: _ToFloat64DType = ..., *, V: onp.ToFloat1D
    ) -> DistanceMetric64: ...
    @overload  # float64 (default), "mahalanobis" with a covariance matrix
    @classmethod
    def get_metric(  # type: ignore[overload-overlap]
        cls, /, metric: Literal["mahalanobis"], dtype: _ToFloat64DType = ..., *, V: onp.ToFloat2D, VI: None = None
    ) -> DistanceMetric64: ...
    @overload  # float64 (default), "mahalanobis" with the inverse of a covariance matrix
    @classmethod
    def get_metric(  # type: ignore[overload-overlap]
        cls, /, metric: Literal["mahalanobis"], dtype: _ToFloat64DType = ..., *, V: onp.ToFloat2D | None = None, VI: _Number2D
    ) -> DistanceMetric64: ...
    @overload  # float64 (default), "pyfunc"
    @classmethod
    def get_metric(  # type: ignore[overload-overlap]
        cls, /, metric: Literal["pyfunc"], dtype: _ToFloat64DType = ..., *, func: _MetricFunc, **kwargs: object
    ) -> DistanceMetric64: ...
    @overload  # float64 (default), a function or a metric object
    @classmethod
    def get_metric(  # type: ignore[overload-overlap]
        cls, /, metric: _MetricFunc | DistanceMetric64, dtype: _ToFloat64DType = ..., **kwargs: object
    ) -> DistanceMetric64: ...
    @overload  # float32, a metric without arguments
    @classmethod
    def get_metric(cls, /, metric: _MetricName, dtype: _ToFloat32DType) -> DistanceMetric32: ...
    @overload  # float32, "minkowski"
    @classmethod
    def get_metric(
        cls, /, metric: _MinkowskiName, dtype: _ToFloat32DType, *, p: Float = 2, w: onp.ToFloat1D | None = None
    ) -> DistanceMetric32: ...
    @overload  # float32, "seuclidean"
    @classmethod
    def get_metric(cls, /, metric: Literal["seuclidean"], dtype: _ToFloat32DType, *, V: onp.ToFloat1D) -> DistanceMetric32: ...
    @overload  # float32, "mahalanobis" with a covariance matrix
    @classmethod
    def get_metric(
        cls, /, metric: Literal["mahalanobis"], dtype: _ToFloat32DType, *, V: onp.ToFloat2D, VI: None = None
    ) -> DistanceMetric32: ...
    @overload  # float32, "mahalanobis" with the inverse of a covariance matrix
    @classmethod
    def get_metric(
        cls, /, metric: Literal["mahalanobis"], dtype: _ToFloat32DType, *, V: onp.ToFloat2D | None = None, VI: _Number2D
    ) -> DistanceMetric32: ...
    @overload  # float32, "pyfunc"
    @classmethod
    def get_metric(
        cls, /, metric: Literal["pyfunc"], dtype: _ToFloat32DType, *, func: _MetricFunc, **kwargs: object
    ) -> DistanceMetric32: ...
    @overload  # float32, a function or a metric object
    @classmethod
    def get_metric(
        cls, /, metric: _MetricFunc | DistanceMetric32, dtype: _ToFloat32DType, **kwargs: object
    ) -> DistanceMetric32: ...
    # NOTE: Cython generates these two to pickle a `DistanceMetric`, whose state is empty. The metrics have a `__reduce__`
    # and a `__setstate__` of their own.
    def __reduce_cython__(self, /) -> tuple[Any, ...]: ...
    def __setstate_cython__(self, pyx_state: tuple[Any, ...], /) -> None: ...

###
# The metrics for `float64` data

METRIC_MAPPING64: Final[dict[str, type[DistanceMetric64]]] = ...

# NOTE: This class cannot be instantiated itself: its `__init__` raises a `NotImplementedError`. The subclasses below only
# list what differs from it, which is the `__init__` of those that take arguments.
# NOTE: `get_metric` does not have the `dtype` of `DistanceMetric.get_metric`: it always returns a metric for `float64`.
# NOTE: The data of `pairwise` is converted to `float64`, and the distances are `float64`.
# NOTE: `rdist_to_dist` and `dist_to_rdist` take a number or an array of numbers, and return the same kind of thing. The
# dtype of floats is kept. Integers can come back as floats, depending on the metric.
# NOTE: This class adds C fields to its base class, so that no class can inherit from it and from another such class,
# e.g. from `DistanceMetric32`.
@disjoint_base
class DistanceMetric64(DistanceMetric):
    def __init__(self, /) -> None: ...
    @override
    def __reduce__(self, /) -> tuple[Callable[[type[Self]], Self], tuple[type[Self]], _State | _PyFuncState]: ...
    @override
    def __getstate__(self, /) -> _State | _PyFuncState: ...
    def __setstate__(self, /, state: _State | _PyFuncState) -> None: ...
    @override  # type: ignore[override]
    @overload  # a metric without arguments
    @classmethod
    def get_metric(cls, /, metric: _MetricName) -> DistanceMetric64: ...  # pyrefly: ignore[bad-override]
    @overload  # "minkowski"
    @classmethod
    def get_metric(cls, /, metric: _MinkowskiName, *, p: Float = 2, w: onp.ToFloat1D | None = None) -> DistanceMetric64: ...
    @overload  # "seuclidean"
    @classmethod
    def get_metric(cls, /, metric: Literal["seuclidean"], *, V: onp.ToFloat1D) -> DistanceMetric64: ...
    @overload  # "mahalanobis" with a covariance matrix
    @classmethod
    def get_metric(cls, /, metric: Literal["mahalanobis"], *, V: onp.ToFloat2D, VI: None = None) -> DistanceMetric64: ...
    @overload  # "mahalanobis" with the inverse of a covariance matrix
    @classmethod
    def get_metric(
        cls, /, metric: Literal["mahalanobis"], *, V: onp.ToFloat2D | None = None, VI: _Number2D
    ) -> DistanceMetric64: ...
    @overload  # "pyfunc"
    @classmethod
    def get_metric(cls, /, metric: Literal["pyfunc"], *, func: _MetricFunc, **kwargs: object) -> DistanceMetric64: ...
    @overload  # a function or a metric object
    @classmethod
    def get_metric(cls, /, metric: _MetricFunc | DistanceMetric64, **kwargs: object) -> DistanceMetric64: ...  # pyright: ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-method-override]
    def _validate_data(self, /, X: _HasShape2D) -> None: ...
    @overload  # a float of numpy
    def rdist_to_dist[FloatingT: npc.floating](self, /, rdist: FloatingT) -> FloatingT: ...
    @overload  # a float
    def rdist_to_dist(self, /, rdist: float) -> float: ...
    @overload  # an integer of numpy
    def rdist_to_dist(self, /, rdist: npc.integer) -> npc.floating | npc.integer: ...
    @overload  # an array of floats
    def rdist_to_dist[FloatingT: npc.floating, ShapeT: tuple[int, ...]](
        self, /, rdist: onp.ArrayND[FloatingT, ShapeT]
    ) -> onp.ArrayND[FloatingT, ShapeT]: ...
    @overload  # an array of integers
    def rdist_to_dist[ShapeT: tuple[int, ...]](
        self, /, rdist: onp.ArrayND[npc.integer, ShapeT]
    ) -> onp.ArrayND[npc.floating | npc.integer, ShapeT]: ...
    @overload  # a float of numpy
    def dist_to_rdist[FloatingT: npc.floating](self, /, dist: FloatingT) -> FloatingT: ...
    @overload  # a float
    def dist_to_rdist(self, /, dist: float) -> float: ...
    @overload  # an integer of numpy
    def dist_to_rdist(self, /, dist: npc.integer) -> npc.floating | npc.integer: ...
    @overload  # an array of floats
    def dist_to_rdist[FloatingT: npc.floating, ShapeT: tuple[int, ...]](
        self, /, dist: onp.ArrayND[FloatingT, ShapeT]
    ) -> onp.ArrayND[FloatingT, ShapeT]: ...
    @overload  # an array of integers
    def dist_to_rdist[ShapeT: tuple[int, ...]](
        self, /, dist: onp.ArrayND[npc.integer, ShapeT]
    ) -> onp.ArrayND[npc.floating | npc.integer, ShapeT]: ...
    def _pairwise_dense_dense(self, /, X: onp.ToFloat2D, Y: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...
    def _pairwise_sparse_sparse(self, /, X: _CSR, Y: _CSR) -> onp.Array2D[np.float64]: ...
    def _pairwise_sparse_dense(self, /, X: _CSR, Y: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...
    def _pairwise_dense_sparse(self, /, X: _Number2D, Y: _CSR) -> onp.Array2D[np.float64]: ...
    def pairwise(self, /, X: onp.ToFloat2D | Sparse, Y: onp.ToFloat2D | Sparse | None = None) -> onp.Array2D[np.float64]: ...

class EuclideanDistance64(DistanceMetric64): ...

class SEuclideanDistance64(DistanceMetric64):
    def __init__(self, /, V: onp.ToFloat1D) -> None: ...

class ManhattanDistance64(DistanceMetric64): ...
class ChebyshevDistance64(DistanceMetric64): ...

class MinkowskiDistance64(DistanceMetric64):
    def __init__(self, /, p: Float, w: onp.ToFloat1D | None = None) -> None: ...

# NOTE: One of `V` and `VI` is needed. `V` is not used if `VI` is passed.
@disjoint_base
class MahalanobisDistance64(DistanceMetric64):
    @overload  # a covariance matrix
    def __init__(self, /, V: onp.ToFloat2D, VI: None = None) -> None: ...
    @overload  # the inverse of a covariance matrix (positional)
    def __init__(self, /, V: onp.ToFloat2D | None, VI: _Number2D) -> None: ...
    @overload  # the inverse of a covariance matrix (keyword)
    def __init__(self, /, V: onp.ToFloat2D | None = None, *, VI: _Number2D) -> None: ...

class HammingDistance64(DistanceMetric64): ...
class CanberraDistance64(DistanceMetric64): ...
class BrayCurtisDistance64(DistanceMetric64): ...
class JaccardDistance64(DistanceMetric64): ...
class MatchingDistance64(DistanceMetric64): ...
class DiceDistance64(DistanceMetric64): ...
class KulsinskiDistance64(DistanceMetric64): ...
class RogersTanimotoDistance64(DistanceMetric64): ...
class RussellRaoDistance64(DistanceMetric64): ...
class SokalMichenerDistance64(DistanceMetric64): ...
class SokalSneathDistance64(DistanceMetric64): ...
class HaversineDistance64(DistanceMetric64): ...

# NOTE: The `**kwargs` are passed to `func` with each pair of samples.
class PyFuncDistance64(DistanceMetric64):
    def __init__(self, /, func: _MetricFunc, **kwargs: object) -> None: ...

###
# The metrics for `float32` data

METRIC_MAPPING32: Final[dict[str, type[DistanceMetric32]]] = ...

# NOTE: This class cannot be instantiated itself: its `__init__` raises a `NotImplementedError`. The subclasses below only
# list what differs from it, which is the `__init__` of those that take arguments.
# NOTE: `get_metric` does not have the `dtype` of `DistanceMetric.get_metric`: it always returns a metric for `float32`.
# NOTE: The data of `pairwise` is converted to `float32`, and the distances are `float32`.
# NOTE: `rdist_to_dist` and `dist_to_rdist` take a number or an array of numbers, and return the same kind of thing. The
# dtype of floats is kept. Integers can come back as floats, depending on the metric.
# NOTE: This class adds C fields to its base class, so that no class can inherit from it and from another such class,
# e.g. from `DistanceMetric64`.
@disjoint_base
class DistanceMetric32(DistanceMetric):
    def __init__(self, /) -> None: ...
    @override
    def __reduce__(self, /) -> tuple[Callable[[type[Self]], Self], tuple[type[Self]], _State | _PyFuncState]: ...
    @override
    def __getstate__(self, /) -> _State | _PyFuncState: ...
    def __setstate__(self, /, state: _State | _PyFuncState) -> None: ...
    @override  # type: ignore[override]
    @overload  # a metric without arguments
    @classmethod
    def get_metric(cls, /, metric: _MetricName) -> DistanceMetric32: ...  # pyrefly: ignore[bad-override]
    @overload  # "minkowski"
    @classmethod
    def get_metric(cls, /, metric: _MinkowskiName, *, p: Float = 2, w: onp.ToFloat1D | None = None) -> DistanceMetric32: ...
    @overload  # "seuclidean"
    @classmethod
    def get_metric(cls, /, metric: Literal["seuclidean"], *, V: onp.ToFloat1D) -> DistanceMetric32: ...
    @overload  # "mahalanobis" with a covariance matrix
    @classmethod
    def get_metric(cls, /, metric: Literal["mahalanobis"], *, V: onp.ToFloat2D, VI: None = None) -> DistanceMetric32: ...
    @overload  # "mahalanobis" with the inverse of a covariance matrix
    @classmethod
    def get_metric(
        cls, /, metric: Literal["mahalanobis"], *, V: onp.ToFloat2D | None = None, VI: _Number2D
    ) -> DistanceMetric32: ...
    @overload  # "pyfunc"
    @classmethod
    def get_metric(cls, /, metric: Literal["pyfunc"], *, func: _MetricFunc, **kwargs: object) -> DistanceMetric32: ...
    @overload  # a function or a metric object
    @classmethod
    def get_metric(cls, /, metric: _MetricFunc | DistanceMetric32, **kwargs: object) -> DistanceMetric32: ...  # pyright: ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-method-override]
    def _validate_data(self, /, X: _HasShape2D) -> None: ...
    @overload  # a float of numpy
    def rdist_to_dist[FloatingT: npc.floating](self, /, rdist: FloatingT) -> FloatingT: ...
    @overload  # a float
    def rdist_to_dist(self, /, rdist: float) -> float: ...
    @overload  # an integer of numpy
    def rdist_to_dist(self, /, rdist: npc.integer) -> npc.floating | npc.integer: ...
    @overload  # an array of floats
    def rdist_to_dist[FloatingT: npc.floating, ShapeT: tuple[int, ...]](
        self, /, rdist: onp.ArrayND[FloatingT, ShapeT]
    ) -> onp.ArrayND[FloatingT, ShapeT]: ...
    @overload  # an array of integers
    def rdist_to_dist[ShapeT: tuple[int, ...]](
        self, /, rdist: onp.ArrayND[npc.integer, ShapeT]
    ) -> onp.ArrayND[npc.floating | npc.integer, ShapeT]: ...
    @overload  # a float of numpy
    def dist_to_rdist[FloatingT: npc.floating](self, /, dist: FloatingT) -> FloatingT: ...
    @overload  # a float
    def dist_to_rdist(self, /, dist: float) -> float: ...
    @overload  # an integer of numpy
    def dist_to_rdist(self, /, dist: npc.integer) -> npc.floating | npc.integer: ...
    @overload  # an array of floats
    def dist_to_rdist[FloatingT: npc.floating, ShapeT: tuple[int, ...]](
        self, /, dist: onp.ArrayND[FloatingT, ShapeT]
    ) -> onp.ArrayND[FloatingT, ShapeT]: ...
    @overload  # an array of integers
    def dist_to_rdist[ShapeT: tuple[int, ...]](
        self, /, dist: onp.ArrayND[npc.integer, ShapeT]
    ) -> onp.ArrayND[npc.floating | npc.integer, ShapeT]: ...
    def _pairwise_dense_dense(self, /, X: onp.ToFloat2D, Y: onp.ToFloat2D) -> onp.Array2D[np.float32]: ...
    def _pairwise_sparse_sparse(self, /, X: _CSR, Y: _CSR) -> onp.Array2D[np.float32]: ...
    def _pairwise_sparse_dense(self, /, X: _CSR, Y: onp.ToFloat2D) -> onp.Array2D[np.float32]: ...
    def _pairwise_dense_sparse(self, /, X: _Number2D, Y: _CSR) -> onp.Array2D[np.float32]: ...
    def pairwise(self, /, X: onp.ToFloat2D | Sparse, Y: onp.ToFloat2D | Sparse | None = None) -> onp.Array2D[np.float32]: ...

class EuclideanDistance32(DistanceMetric32): ...

class SEuclideanDistance32(DistanceMetric32):
    def __init__(self, /, V: onp.ToFloat1D) -> None: ...

class ManhattanDistance32(DistanceMetric32): ...
class ChebyshevDistance32(DistanceMetric32): ...

class MinkowskiDistance32(DistanceMetric32):
    def __init__(self, /, p: Float, w: onp.ToFloat1D | None = None) -> None: ...

# NOTE: One of `V` and `VI` is needed. `V` is not used if `VI` is passed.
@disjoint_base
class MahalanobisDistance32(DistanceMetric32):
    @overload  # a covariance matrix
    def __init__(self, /, V: onp.ToFloat2D, VI: None = None) -> None: ...
    @overload  # the inverse of a covariance matrix (positional)
    def __init__(self, /, V: onp.ToFloat2D | None, VI: _Number2D) -> None: ...
    @overload  # the inverse of a covariance matrix (keyword)
    def __init__(self, /, V: onp.ToFloat2D | None = None, *, VI: _Number2D) -> None: ...

class HammingDistance32(DistanceMetric32): ...
class CanberraDistance32(DistanceMetric32): ...
class BrayCurtisDistance32(DistanceMetric32): ...
class JaccardDistance32(DistanceMetric32): ...
class MatchingDistance32(DistanceMetric32): ...
class DiceDistance32(DistanceMetric32): ...
class KulsinskiDistance32(DistanceMetric32): ...
class RogersTanimotoDistance32(DistanceMetric32): ...
class RussellRaoDistance32(DistanceMetric32): ...
class SokalMichenerDistance32(DistanceMetric32): ...
class SokalSneathDistance32(DistanceMetric32): ...
class HaversineDistance32(DistanceMetric32): ...

# NOTE: The `**kwargs` are passed to `func` with each pair of samples.
class PyFuncDistance32(DistanceMetric32):
    def __init__(self, /, func: _MetricFunc, **kwargs: object) -> None: ...
