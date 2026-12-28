from collections.abc import Callable, Iterable, Sequence
from types import ModuleType
from typing import Any, Final, Literal, overload

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Int, Sparse

type _Number = npc.floating | npc.integer | np.bool
# The targets, of any type: a sequence, an array, a series, a dataframe or sparse data
# NOTE: Some projects annotate the `y` of their estimators as `ArrayLike`, so it has to be accepted. On its own it is not enough:
# mypy would then reject a list of lists whose rows hold different kinds of numbers, e.g. `[[0.5, 1.5], [0, 1]]`.
type _ToTarget = npt.ArrayLike | Sequence[Any] | Sparse
# What `type_of_target` returns, without "unknown"
type _TargetType = Literal[
    "continuous", "continuous-multioutput", "binary", "multiclass", "multiclass-multioutput", "multilabel-indicator"
]

###

# NOTE: This returns a `set` for data that are not an array, a series or a dataframe, e.g. for a list.
@overload
def _unique_multiclass[ScalarT: np.generic](y: onp.CanArrayND[ScalarT], xp: ModuleType | None = None) -> onp.Array1D[ScalarT]: ...
@overload
def _unique_multiclass[T](y: Iterable[T], xp: ModuleType | None = None) -> set[T]: ...
def _unique_indicator(y: onp.ToFloat2D | Sparse, xp: ModuleType | None = None) -> onp.Array1D[np.int64]: ...

_FN_UNIQUE_LABELS: Final[dict[str, Callable[..., onp.Array1D[Any] | set[Any]]]] = ...

# NOTE: The labels keep the type that they have in the data. For a label indicator matrix, they are the indices of its columns.
def unique_labels(*ys: _ToTarget, ys_types: set[Any] | None = None) -> onp.Array1D[Any]: ...
def _is_integral_float(y: onp.ArrayND[Any]) -> bool: ...
def is_multilabel(y: object) -> bool: ...
def check_classification_targets(y: _ToTarget) -> None: ...

# NOTE: With `raise_unknown=True`, a target of an unknown type raises a `ValueError`.
@overload
def type_of_target(y: _ToTarget, input_name: str = "", *, raise_unknown: Literal[True]) -> _TargetType: ...
@overload
def type_of_target(y: _ToTarget, input_name: str = "", raise_unknown: bool = False) -> _TargetType | Literal["unknown"]: ...

# NOTE: This returns `True` on the first call, and then sets the `classes_` of `clf`.
def _check_partial_fit_first_call(clf: object, classes: npt.ArrayLike | None = None) -> bool: ...

# NOTE: This returns three lists with an item for each column of `y`: its classes, their number, and the share of each class.
# NOTE: `y` is documented as array-like, but only arrays and sparse data work.
@overload  # dense
def class_distribution[ScalarT: np.generic](
    y: onp.Array2D[ScalarT], sample_weight: onp.ToFloat1D | None = None
) -> tuple[list[onp.Array1D[ScalarT]], list[int], list[onp.Array1D[np.float64]]]: ...
@overload  # sparse
def class_distribution[ScalarT: npc.number | np.bool](
    y: sp.spmatrix[ScalarT] | sp.sparray[ScalarT], sample_weight: onp.ToFloat1D | None = None
) -> tuple[list[onp.Array1D[ScalarT]], list[int], list[onp.Array1D[np.float64]]]: ...

# NOTE: The first two are documented as array-like as well, but have to be arrays.
def _ovr_decision_function(
    predictions: onp.Array2D[_Number], confidences: onp.Array2D[_Number], n_classes: Int
) -> onp.Array2D[np.float64]: ...
