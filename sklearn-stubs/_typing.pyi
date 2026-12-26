# NOTE(scikit-learn-stubs): This private module does not exist at runtime, so it can only be imported while type-checking.
# It holds the types that the stubs share, so that the same kind of argument is annotated in the same way everywhere, see
# the "Typing conventions" in `CONTRIBUTING.md`. It has no stable API.

from collections.abc import Sequence

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

__all__ = [
    "Bool",
    "Float",
    "Int",
    "Label",
    "Sparse",
    "ToFloat1D2D",
    "ToLabel1D",
    "ToLabel1DOrIndicator",
    "ToRandomState",
    "ToStr1D",
]

###
# Scalars
#
# scikit-learn validates the parameters of its estimators and of most of its functions, and that validation also accepts
# the scalars of numpy, e.g. the `np.int64` that `np.argmax` returns. These aliases match what it accepts.

# `bool`: the "boolean" constraint
type Bool = bool | np.bool
# `int`: the constraint `Integral`, or an `Interval` of it, which also accepts a `bool`, but not a `np.bool`
type Int = int | npc.integer
# `float`: the constraint `Real`, or an `Interval` of it, which also accepts the integers
type Float = float | npc.floating | npc.integer

# `int, RandomState instance or None`: the "random_state" constraint, without the `None`
# NOTE: scikit-learn does not accept a `numpy.random.Generator`.
type ToRandomState = Int | np.random.RandomState

# A class label, e.g. `pos_label`: `int, float, bool or str`
type Label = Float | Bool | str

###
# Arrays
#
# The dense array-likes are annotated with the types of `optype.numpy`, e.g. `onp.ToFloat2D` for an
# `array-like of shape (n_samples, n_features)`. Only the types that are missing there are defined here.

# `sparse matrix`: a sparse matrix or a sparse array of scipy, in any format
type Sparse = sp.spmatrix | sp.sparray

# `array-like of shape (n_samples,) or (n_samples, n_outputs)`: numbers in one or in two dimensions, e.g. the targets of a
# regressor with one or with several outputs
# NOTE: This is not `onp.ToFloat1D | onp.ToFloat2D`. With that union, mypy cannot tell which of the two a list of lists is
# meant to be, and then rejects one whose rows hold different kinds of numbers, e.g. `[[0.5, 1.5], [0, 1]]`. This is one
# sequence instead, which holds either the numbers or the rows. It therefore also accepts a list that mixes the two.
type ToFloat1D2D = onp.CanArrayND[npc.floating | npc.integer | np.bool] | Sequence[onp.ToFloat | onp.ToFloat1D]

# `array-like of shape (n_samples,)` that holds class labels, which are numbers, booleans or strings
type ToLabel1D = onp.ToArray1D[float | str, npc.floating | npc.integer | np.bool | np.str_ | np.object_]

# `1d array-like, or label indicator array`: the class label of each sample, or for multilabel targets a label indicator
# matrix, which has a row for each sample that marks the labels of that sample with a 1
# NOTE: This is not `ToLabel1D | onp.ToFloat2D`, for the same reason as `ToFloat1D2D`: with that union, mypy rejects an
# indicator matrix whose rows hold different kinds of numbers, e.g. `[[0, 1.0], [1, 1]]`. This is one sequence instead,
# which holds either the labels or the rows. It therefore also accepts a list that mixes the two.
type ToLabel1DOrIndicator = (
    onp.CanArrayND[npc.floating | npc.integer | np.bool | np.str_ | np.object_]
    | Sequence[float | str | npc.floating | npc.integer | np.bool | np.str_ | np.object_ | onp.ToFloat1D]
)

# `array-like of str`, e.g. the names of the features
# NOTE: This is not `onp.ToArray1D[str, np.object_ | np.str_]`, because that also accepts the sequences that mix `str` with
# numpy scalars, which `numpy.typing.ArrayLike` does not. An override of `get_feature_names_out` that annotates
# `input_features` as `ArrayLike` would then be reported as incompatible.
type ToStr1D = Sequence[str] | onp.CanArrayND[np.object_ | np.str_]
