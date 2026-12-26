from collections.abc import Callable
from typing import Any, assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import optype.numpy.compat as npc

from sklearn.metrics.cluster import _bicluster, consensus_score
from sklearn.metrics.cluster._bicluster import _check_rows_and_columns, _jaccard, _pairwise_similarity

type _Number = npc.floating | npc.integer | np.bool
type _Indicators = onp.Array2D[_Number]

# two sets of biclusters, like the `biclusters_` of a biclustering estimator: the indicators of the rows and those of the
# columns, which have a row for each bicluster that marks the rows or the columns of the data that belong to it
rows_a: onp.Array2D[np.bool]
columns_a: onp.Array2D[np.bool]
rows_b: onp.Array2D[np.bool]
columns_b: onp.Array2D[np.bool]
a: tuple[onp.Array2D[np.bool], onp.Array2D[np.bool]]
b: tuple[onp.Array2D[np.bool], onp.Array2D[np.bool]]
# the same indicators as numbers
rows_int: onp.Array2D[np.int64]
columns_float: onp.Array2D[np.float32]
# the indicators of one bicluster
row: onp.Array1D[np.bool]
column: onp.Array1D[np.bool]
row_int: onp.Array1D[np.int64]
column_int: onp.Array1D[np.int64]
row_float: onp.Array1D[np.float32]
column_float: onp.Array1D[np.float32]

# functions that return the similarity of two biclusters, from the indicators of the first and of the second one
similarity: Callable[[onp.Array1D[np.bool], onp.Array1D[np.bool], onp.Array1D[np.bool], onp.Array1D[np.bool]], float]
similarity_of_arrays: Callable[[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]], np.float64]
similarity_of_integers: Callable[
    [npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]], np.bool
]
not_a_similarity: Callable[[onp.Array1D[np.bool], onp.Array1D[np.bool], onp.Array1D[np.bool], onp.Array1D[np.bool]], str]
similarity_of_rows: Callable[[onp.Array1D[np.bool], onp.Array1D[np.bool]], float]

###
# The consensus score of two sets of biclusters is a number.

assert_type(consensus_score(a, b), float)
assert_type(consensus_score(a=a, b=b, similarity="jaccard"), float)
assert_type(consensus_score((rows_a, columns_a), (rows_b, columns_b)), float)
# the indicators are booleans or numbers in two dimensions
assert_type(
    consensus_score(
        ([[True, False], [False, True]], [[False, True], [True, False]]),
        ([[False, True], [True, False]], [[True, False], [False, True]]),
    ),
    float,
)
assert_type(consensus_score(([[1, 0], [0, 1]], [[0, 1], [1, 0]]), ([[0.0, 1.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]])), float)
assert_type(consensus_score((rows_int, columns_float), b), float)
assert_type(consensus_score(a, (rows_int, columns_float)), float)

# the similarity of two biclusters is the Jaccard coefficient, or what a function returns
assert_type(consensus_score(a, b, similarity=similarity), float)
assert_type(consensus_score(a, b, similarity=similarity_of_arrays), float)
assert_type(consensus_score(a, b, similarity=similarity_of_integers), float)
assert_type(consensus_score(a, b, similarity=_jaccard), float)

consensus_score(a)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
consensus_score(a, b, "jaccard")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
consensus_score(None, b)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score(a, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the two sets are tuples of two
consensus_score([rows_a, columns_a], b)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score(a, [rows_b, columns_b])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score(rows_a, b)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score(a, rows_b)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score((rows_a,), b)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score(a, (rows_b,))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score((rows_a, columns_a, columns_a), b)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score(a, (rows_b, columns_b, columns_b))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the indicators have two dimensions
consensus_score(([True, False], columns_a), b)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score((rows_a, [True, False]), b)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score(a, ([True, False], columns_b))  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score(a, (rows_b, [True, False]))  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score(([["a", "b"], ["c", "d"]], columns_a), b)  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score(a, (rows_b, None))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score(a, b, similarity="dice")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score(a, b, similarity=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
consensus_score(a, b, similarity=not_a_similarity)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the function gets the indicators of the rows and of the columns of both biclusters
consensus_score(a, b, similarity=similarity_of_rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The private functions

assert_type(_bicluster.__all__, list[str])

# the indicators as arrays
assert_type(_check_rows_and_columns(a, b), tuple[_Indicators, _Indicators, _Indicators, _Indicators])
assert_type(_check_rows_and_columns(a=a, b=b), tuple[_Indicators, _Indicators, _Indicators, _Indicators])
assert_type(
    _check_rows_and_columns(([[1, 0], [0, 1]], [[0, 1], [1, 0]]), ([[0.0, 1.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]])),
    tuple[_Indicators, _Indicators, _Indicators, _Indicators],
)

_check_rows_and_columns(a)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_check_rows_and_columns(None, b)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_rows_and_columns(a, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_rows_and_columns((rows_a,), b)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_check_rows_and_columns(a, (rows_b,))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the Jaccard coefficient of two biclusters
assert_type(_jaccard(row, column, row, column), npc.floating)
assert_type(_jaccard(a_rows=row, a_cols=column, b_rows=row, b_cols=column), npc.floating)
assert_type(_jaccard(row_int, column_int, row_int, column_int), npc.floating)
# it is `float32` here
assert_type(_jaccard(row_float, column_float, row_float, column_float), npc.floating)

_jaccard(row, column, row)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
# the indicators are arrays here
_jaccard([True, False, True, False], column, row, column)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_jaccard(row, [True, True, False], row, column)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_jaccard(row, column, [True, False, True, False], column)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_jaccard(row, column, row, [True, True, False])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_jaccard(None, column, row, column)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_jaccard(row, None, row, column)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_jaccard(row, column, None, column)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_jaccard(row, column, row, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# the similarity of each bicluster of the first set to each one of the second set
assert_type(_pairwise_similarity(a, b, _jaccard), onp.Array2D[Any])
assert_type(_pairwise_similarity(a=a, b=b, similarity=similarity), onp.Array2D[Any])
assert_type(_pairwise_similarity((rows_a, columns_a), (rows_b, columns_b), similarity_of_arrays), onp.Array2D[Any])

_pairwise_similarity(a, b)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_pairwise_similarity(None, b, _jaccard)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pairwise_similarity(a, None, _jaccard)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pairwise_similarity((rows_a,), b, _jaccard)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pairwise_similarity(a, (rows_b,), _jaccard)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the name of the Jaccard coefficient is only known to `consensus_score`
_pairwise_similarity(a, b, "jaccard")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pairwise_similarity(a, b, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pairwise_similarity(a, b, not_a_similarity)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_pairwise_similarity(a, b, similarity_of_rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
