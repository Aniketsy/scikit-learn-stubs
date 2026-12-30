from collections.abc import Callable
from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

from sklearn.utils.graph import _fix_connected_components, single_source_shortest_path_length

X: onp.Array2D[np.float64]
X_sparse: sp.csr_matrix[np.float64]
X_array: sp.csr_array[np.float64]
graph: onp.Array2D[np.int64]
graph_bool: onp.Array2D[np.bool]
graph_list: list[list[int]]
graph_lil: sp.lil_array[np.float64]
graph_csr: sp.csr_matrix[np.float64]
graph_any: sp.spmatrix | sp.sparray
labels: onp.Array1D[np.int32]
labels64: onp.Array1D[np.int64]
labels_float: onp.Array1D[np.float64]
np_int: np.int64
names: onp.Array2D[np.str_]
unknown: Any
metric_name: str

###
# single_source_shortest_path_length

assert_type(single_source_shortest_path_length(graph, 0), dict[int, int])
assert_type(single_source_shortest_path_length(graph_bool, np_int), dict[int, int])
assert_type(single_source_shortest_path_length(graph_list, 0, cutoff=1), dict[int, int])
assert_type(single_source_shortest_path_length([[0, 1.5], [1, 0]], 0, cutoff=None), dict[int, int])
assert_type(single_source_shortest_path_length(graph_lil, 0, cutoff=np_int), dict[int, int])
assert_type(single_source_shortest_path_length(graph_any, 0), dict[int, int])
assert_type(single_source_shortest_path_length(graph=graph_csr, source=0), dict[int, int])
assert_type(single_source_shortest_path_length(unknown, 0), dict[int, int])

single_source_shortest_path_length(graph)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
single_source_shortest_path_length(source=0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
# the cutoff can only be passed by its name
single_source_shortest_path_length(graph, 0, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
single_source_shortest_path_length(graph, 0, target=1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
single_source_shortest_path_length(None, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
single_source_shortest_path_length([0, 1, 0], 0)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
single_source_shortest_path_length(names, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# neighbors in a dictionary, like in networkx
single_source_shortest_path_length({0: [1], 1: [0]}, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
single_source_shortest_path_length(graph, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
single_source_shortest_path_length(graph, 0.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
single_source_shortest_path_length(graph, "a")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
single_source_shortest_path_length(graph, [0, 1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
single_source_shortest_path_length(graph, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
single_source_shortest_path_length(graph, 0, cutoff=1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
single_source_shortest_path_length(graph, 0, cutoff="1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# _fix_connected_components

def distance(a: onp.Array1D[np.float64], b: onp.Array1D[np.float64]) -> float: ...

metric: Callable[[onp.Array1D[np.float64], onp.Array1D[np.float64]], np.float32]

# the graph itself is changed and returned
assert_type(_fix_connected_components(X, graph_lil, 2, labels), sp.lil_array[np.float64])
assert_type(_fix_connected_components(X_sparse, graph_csr, np_int, labels, "connectivity"), sp.csr_matrix[np.float64])
assert_type(_fix_connected_components(X_array, graph_lil, 2, labels64), sp.lil_array[np.float64])
assert_type(_fix_connected_components(X, graph_lil, 2, labels, "distance", "minkowski", p=3), sp.lil_array[np.float64])
assert_type(
    _fix_connected_components(
        X=X, graph=graph_lil, n_connected_components=2, component_labels=labels, mode="distance", metric=distance
    ),
    sp.lil_array[np.float64],
)
assert_type(_fix_connected_components(X, graph_lil, 2, labels, metric=metric), sp.lil_array[np.float64])
assert_type(_fix_connected_components(X, graph_lil, 2, labels, metric=metric_name), sp.lil_array[np.float64])

_fix_connected_components(X, graph_lil, 2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_fix_connected_components(X, graph_lil, component_labels=labels)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_fix_connected_components(X, n_connected_components=2, component_labels=labels)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_fix_connected_components(graph=graph_lil, n_connected_components=2, component_labels=labels)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_fix_connected_components(None, graph_lil, 2, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(graph_list, graph_lil, 2, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(labels_float, graph_lil, 2, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph, 2, labels)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
_fix_connected_components(X, None, 2, labels)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
_fix_connected_components(X, graph_lil, 2.0, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph_lil, None, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph_lil, "2", labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph_lil, [2], labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph_lil, labels, labels)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph_lil, 2, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph_lil, 2, [0, 0, 1, 1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph_lil, 2, graph)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph_lil, 2, labels_float)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph_lil, 2, labels, "distances")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph_lil, 2, labels, mode="distances")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph_lil, 2, labels, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph_lil, 2, labels, metric=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_fix_connected_components(X, graph_lil, 2, labels, metric=2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the options of the metric can only be passed by their names
_fix_connected_components(X, graph_lil, 2, labels, "distance", "minkowski", 3)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
