# NOTE(scikit-learn-stubs): This private module does not exist at runtime, so it can only be imported while type-checking.
# It holds the types that the stubs share, so that the same kind of argument is annotated in the same way everywhere, see
# `TYPING_CONVENTIONS.md`. It has no stable API.

from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol, type_check_only

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn.base import BaseEstimator

__all__ = [
    "Bool",
    "Estimator",
    "Float",
    "Int",
    "Label",
    "ScorerCallable",
    "ScorerName",
    "Sparse",
    "ToCategory1D",
    "ToCategory2D",
    "ToFloat1D2D",
    "ToLabel1D",
    "ToLabel1D2D",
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

# `array-like of shape (n_samples,) or (n_samples, n_outputs)` that holds class labels, e.g. the targets of a classifier with
# one or with several outputs
# NOTE: This is one sequence for the same reason as the two above. It therefore also accepts a list that mixes labels and rows.
type ToLabel1D2D = (
    onp.CanArrayND[npc.floating | npc.integer | np.bool | np.str_ | np.object_]
    | Sequence[float | str | npc.floating | npc.integer | np.bool | np.str_ | np.object_ | ToLabel1D]
)

# One row of a table, or one value for each of its features: a list, a tuple or another sequence, but not a `str`
# NOTE: A `str` is also a sequence (of its characters), so a `Sequence[object]` would accept it.
# The two methods below keep the wrong types out: with a `str`, `in` only works for another `str`, and not for any object.
# A `dict` and a `set` have no `index` method.
@type_check_only
class _SequenceNotStr(Protocol):
    def __contains__(self, value: object, /) -> bool: ...
    def index(self, value: Any, /) -> int: ...

# `array-like of shape (n_features,)` that holds one category for each feature, e.g. the `drop` of a `OneHotEncoder`
type ToCategory1D = onp.CanArrayND[Any] | _SequenceNotStr

# `array-like of shape (n_samples, n_features)` that holds categories, which are text, numbers, or both, e.g. the `X` of a
# `OneHotEncoder`
# NOTE: The values in a row are not checked, because mypy sees a mixed row like `["Male", 1]` as a `list[object]`.
# A list of text like `["cat", "dog"]` is rejected, because the data needs two dimensions. An array is not checked for this.
type ToCategory2D = onp.CanArrayND[Any] | Sequence[ToCategory1D]

# `array-like of str`, e.g. the names of the features
# NOTE: This is not `onp.ToArray1D[str, np.object_ | np.str_]`, because that also accepts the sequences that mix `str` with
# numpy scalars, which `numpy.typing.ArrayLike` does not. An override of `get_feature_names_out` that annotates
# `input_features` as `ArrayLike` would then be reported as incompatible.
type ToStr1D = Sequence[str] | onp.CanArrayND[np.object_ | np.str_]

###
# Estimators
#
# scikit-learn does not require that an estimator inherits from `BaseEstimator`. Where it is passed as an argument, the
# `HasMethods` constraint only checks that it has the methods that are needed.

@type_check_only
class _HasFit(Protocol):
    def fit(self, /, *args: Any, **kwargs: Any) -> Any: ...

# `estimator object implementing 'fit'`: the constraint `HasMethods("fit")`
# NOTE: This is not the protocol alone, although `BaseEstimator` itself has no `fit`. A `BaseEstimator` is what mypy infers
# for the items of a list or of a `dict` that holds several estimators, e.g. in `for model in [Ridge(), Lasso()]`, and it
# is how a function that takes any estimator is often annotated. Such a value is assumed to have the method.
type Estimator = BaseEstimator | _HasFit

###
# Scoring
#
# A `scoring` parameter accepts the name of a scorer or a scorer, and for several scores a list of names, or a `dict` of
# names or scorers.

# `str`: the name of a scorer, which is the constraint `StrOptions(set(get_scorer_names()))`
type ScorerName = Literal[
    "accuracy",
    "adjusted_mutual_info_score",
    "adjusted_rand_score",
    "average_precision",
    "balanced_accuracy",
    "completeness_score",
    "d2_absolute_error_score",
    "d2_brier_score",
    "d2_log_loss_score",
    "explained_variance",
    "f1",
    "f1_macro",
    "f1_micro",
    "f1_samples",
    "f1_weighted",
    "fowlkes_mallows_score",
    "homogeneity_score",
    "jaccard",
    "jaccard_macro",
    "jaccard_micro",
    "jaccard_samples",
    "jaccard_weighted",
    "matthews_corrcoef",
    "mutual_info_score",
    "neg_brier_score",
    "neg_log_loss",
    "neg_max_error",
    "neg_mean_absolute_error",
    "neg_mean_absolute_percentage_error",
    "neg_mean_gamma_deviance",
    "neg_mean_poisson_deviance",
    "neg_mean_squared_error",
    "neg_mean_squared_log_error",
    "neg_median_absolute_error",
    "neg_negative_likelihood_ratio",
    "neg_root_mean_squared_error",
    "neg_root_mean_squared_log_error",
    "normalized_mutual_info_score",
    "positive_likelihood_ratio",
    "precision",
    "precision_macro",
    "precision_micro",
    "precision_samples",
    "precision_weighted",
    "r2",
    "rand_score",
    "recall",
    "recall_macro",
    "recall_micro",
    "recall_samples",
    "recall_weighted",
    "roc_auc",
    "roc_auc_ovo",
    "roc_auc_ovo_weighted",
    "roc_auc_ovr",
    "roc_auc_ovr_weighted",
    "top_k_accuracy",
    "v_measure_score",
]

# `callable`: a scorer. It is called as `scorer(estimator, X, y)`, and returns a score, or a `dict` that maps the names of
# several scores to their values.
# NOTE: A metric such as `accuracy_score` is not a scorer, because it is called as `metric(y_true, y_pred)`. It has only
# two positional parameters, and is therefore rejected. `make_scorer` turns a metric into a scorer.
type ScorerCallable = Callable[[Any, Any, Any], object]
