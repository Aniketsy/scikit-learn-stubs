from typing import Any, Literal, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

# NOTE: `sklearn.metrics.cluster` imports this function from here, so it is re-exported.
from ._expected_mutual_info_fast import expected_mutual_information as expected_mutual_information
from sklearn._typing import Bool, Float, Sparse, ToLabel1D

type _AverageMethod = Literal["min", "geometric", "arithmetic", "max"]

# The dtypes of the numbers
type _Number = npc.floating | npc.integer | np.bool
# The labels as `check_clusterings` returns them: in one dimension, with the dtype that they came with
type _Labels = onp.Array1D[_Number | np.str_ | np.object_]
# The dtype of the counts: the type of a numpy scalar or of a Python number, a dtype, or its name
type _ToDType = type[complex | npc.number | np.bool] | np.dtype[npc.number | np.bool] | str
# A sparse contingency matrix: a CSR matrix, or a CSR array with `sklearn.set_config(sparse_interface="sparray")`
type _CSR[ScalarT: npc.number | np.bool] = sp.csr_matrix[ScalarT] | sp.csr_array[ScalarT]

###
# NOTE: The labels of the classes and of the clusters are numbers, booleans or strings, like the targets of a classifier.
# Numbers that are not whole are used as labels as well, with a `UserWarning`.

def check_clusterings(labels_true: ToLabel1D, labels_pred: ToLabel1D) -> tuple[_Labels, _Labels]: ...

# NOTE: These are the entropies of two labelings. "min" and "max" return one of the two, the other ones an `np.float64`.
def _generalized_average(U: float, V: float, average_method: _AverageMethod) -> float: ...

# NOTE: The counts are `int64`, unless another `dtype` is passed. `eps` is added to them, so that the dtype is then the one
# of that sum: `float64` for `int64` counts and a `float`, but `int64` for an `int`.
# NOTE: `eps` cannot be combined with `sparse=True`, so it is only accepted if `sparse` is known to be `False`.
# NOTE: The labels cannot be `None` here, although the validation of the parameters lets it through: that raises an
# `IndexError`. `dtype=None` is not accepted either: it does not give the default, but `float64`.
@overload  # dense, `int64` (default)
def contingency_matrix(
    labels_true: ToLabel1D,
    labels_pred: ToLabel1D,
    *,
    eps: None = None,
    sparse: Literal[False] = False,
    dtype: onp.AnyInt64DType = ...,
) -> onp.Array2D[np.int64]: ...
@overload  # dense, another dtype or `eps`
def contingency_matrix(
    labels_true: ToLabel1D,
    labels_pred: ToLabel1D,
    *,
    eps: Float | None = None,
    sparse: Literal[False] = False,
    dtype: _ToDType = ...,
) -> onp.Array2D[Any]: ...
@overload  # sparse, `int64` (default)
def contingency_matrix(
    labels_true: ToLabel1D, labels_pred: ToLabel1D, *, eps: None = None, sparse: Literal[True], dtype: onp.AnyInt64DType = ...
) -> _CSR[np.int64]: ...
@overload  # sparse, another dtype
def contingency_matrix(
    labels_true: ToLabel1D, labels_pred: ToLabel1D, *, eps: None = None, sparse: Literal[True], dtype: _ToDType
) -> _CSR[Any]: ...
@overload  # dense or sparse
def contingency_matrix(
    labels_true: ToLabel1D, labels_pred: ToLabel1D, *, eps: None = None, sparse: Bool, dtype: _ToDType = ...
) -> onp.Array2D[Any] | _CSR[Any]: ...

###

def pair_confusion_matrix(labels_true: ToLabel1D, labels_pred: ToLabel1D) -> onp.Array2D[np.int64]: ...
def rand_score(labels_true: ToLabel1D, labels_pred: ToLabel1D) -> float: ...
def adjusted_rand_score(labels_true: ToLabel1D, labels_pred: ToLabel1D) -> float: ...

###

def homogeneity_completeness_v_measure(
    labels_true: ToLabel1D, labels_pred: ToLabel1D, *, beta: Float = 1.0
) -> tuple[float, float, float]: ...
def homogeneity_score(labels_true: ToLabel1D, labels_pred: ToLabel1D) -> float: ...
def completeness_score(labels_true: ToLabel1D, labels_pred: ToLabel1D) -> float: ...
def v_measure_score(labels_true: ToLabel1D, labels_pred: ToLabel1D, *, beta: Float = 1.0) -> float: ...

###

# NOTE: The labels are not used if a contingency matrix is passed, so only then they can be `None`. The counts of that
# matrix are converted to integers.
@overload
def mutual_info_score(labels_true: ToLabel1D, labels_pred: ToLabel1D, *, contingency: None = None) -> float: ...
@overload
def mutual_info_score(
    labels_true: ToLabel1D | None, labels_pred: ToLabel1D | None, *, contingency: onp.ToFloat2D | Sparse
) -> float: ...
def adjusted_mutual_info_score(
    labels_true: ToLabel1D, labels_pred: ToLabel1D, *, average_method: _AverageMethod = "arithmetic"
) -> float: ...
def normalized_mutual_info_score(
    labels_true: ToLabel1D, labels_pred: ToLabel1D, *, average_method: _AverageMethod = "arithmetic"
) -> float: ...

###

def fowlkes_mallows_score(labels_true: ToLabel1D, labels_pred: ToLabel1D) -> float: ...
def _entropy(labels: ToLabel1D) -> float: ...
