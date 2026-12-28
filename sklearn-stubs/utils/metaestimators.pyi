from abc import ABCMeta, abstractmethod
from collections.abc import Collection, Iterable, Sized
from typing import Any, Self

import optype.numpy as onp

from sklearn._typing import Sparse
from sklearn.base import BaseEstimator
from sklearn.utils._available_if import available_if
from sklearn.utils._tags import _HasTags

__all__ = ["available_if"]

# NOTE: `attr` is the name of the attribute that holds the list of `(name, estimator)` tuples, e.g. "steps" for a `Pipeline`.
class _BaseComposition(BaseEstimator, metaclass=ABCMeta):
    @abstractmethod
    def __init__(self, /) -> None: ...
    def _get_params(self, /, attr: str, deep: bool = True) -> dict[str, Any]: ...
    def _set_params(self, /, attr: str, **params: Any) -> Self: ...
    def _replace_estimator(self, /, attr: str, name: str, new_val: object) -> None: ...
    def _validate_names(self, /, names: Collection[str]) -> None: ...
    def _check_estimators_are_instances(self, /, estimators: Iterable[object]) -> None: ...

# NOTE: This returns the selected samples of `X` and `y`, each as the same kind of data. A tuple becomes a list, but that is not
# described here.
def _safe_split[XT: Sized | Sparse, YT: Sized | Sparse | None](
    estimator: _HasTags, X: XT, y: YT, indices: onp.ToInt1D, train_indices: onp.ToInt1D | None = None
) -> tuple[XT, YT]: ...
