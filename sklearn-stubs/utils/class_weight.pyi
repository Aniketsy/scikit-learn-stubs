from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import optype.numpy as onp

from sklearn._typing import Float, Sparse, ToLabel1D, ToLabel1D2D

# The weights of the classes: "balanced", or a `dict` that maps the label of a class to its weight
type _ClassWeight = Mapping[Any, Float] | Literal["balanced"]

# NOTE: `classes` has to be an array, e.g. from `np.unique(y)`.
def compute_class_weight(
    class_weight: _ClassWeight | None, *, classes: onp.ArrayND[Any], y: ToLabel1D, sample_weight: onp.ToFloat1D | None = None
) -> onp.Array1D[np.float64]: ...

# NOTE: For several outputs, the weights can be a list with an item for each column of `y`: a `dict`, "balanced" or `None`. These
# items are `Any`, because the type-checkers do not agree on the type of a list like `[{0: 1, 1: 2.5}, {0: 1, 1: 1}]`.
# NOTE: `indices` can only be used with "balanced".
def compute_sample_weight(
    class_weight: _ClassWeight | list[Any] | None, y: ToLabel1D2D | Sparse, *, indices: onp.ToInt1D | None = None
) -> onp.Array1D[np.float64]: ...
