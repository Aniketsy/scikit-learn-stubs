from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

__all__ = ["consensus_score"]

# The dtypes of the indicators
type _Number = npc.floating | npc.integer | np.bool
# A set of biclusters, like the `biclusters_` of a biclustering estimator: the indicators of the rows and those of the
# columns. Both have a row for each bicluster, which marks the rows or the columns of the data that belong to it.
type _Biclusters = tuple[onp.ToFloat2D, onp.ToFloat2D]
# The indicators as `_check_rows_and_columns` returns them: as arrays, with the dtype that they came with
type _Indicators = onp.Array2D[_Number]
# The indicators of one bicluster as a similarity function gets them. Their dtype depends on what was passed.
type _Indicator = onp.Array1D[Any]
# A function that returns the similarity of two biclusters. It is called with the row and the column indicators of the
# first one, and then with those of the second one.
type _Similarity = Callable[[_Indicator, _Indicator, _Indicator, _Indicator], onp.ToFloat]

###

def _check_rows_and_columns(a: _Biclusters, b: _Biclusters) -> tuple[_Indicators, _Indicators, _Indicators, _Indicators]: ...

# NOTE: This one needs arrays. The coefficient is `float64`, or `float32` for indicators of that dtype.
def _jaccard(
    a_rows: onp.Array1D[_Number], a_cols: onp.Array1D[_Number], b_rows: onp.Array1D[_Number], b_cols: onp.Array1D[_Number]
) -> npc.floating: ...

# NOTE: The dtype of the similarity matrix depends on what `similarity` returns.
def _pairwise_similarity(a: _Biclusters, b: _Biclusters, similarity: _Similarity) -> onp.Array2D[Any]: ...

# NOTE: The two sets of biclusters have to be tuples: the validation of the parameters rejects a list.
def consensus_score(a: _Biclusters, b: _Biclusters, *, similarity: Literal["jaccard"] | _Similarity = "jaccard") -> float: ...
