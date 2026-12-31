from typing import Self, assert_type

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

from sklearn._typing import (
    Bool,
    Estimator,
    Float,
    Int,
    Label,
    ScorerCallable,
    ScorerName,
    Sparse,
    ToCategory1D,
    ToCategory2D,
    ToFloat1D2D,
    ToLabel1D,
    ToLabel1D2D,
    ToLabel1DOrIndicator,
    ToRandomState,
    ToStr1D,
)
from sklearn.base import BaseEstimator, RegressorMixin

# Functions whose parameters are annotated in the way that `TYPING_CONVENTIONS.md` describes.
def _flag(copy: Bool) -> None: ...
def _integer(max_iter: Int) -> None: ...
def _number(tol: Float) -> None: ...
def _verbose(verbose: Int | Bool) -> None: ...
def _random_state(random_state: ToRandomState | None) -> None: ...
def _label(pos_label: Label) -> None: ...
def _labels(y: ToLabel1D) -> None: ...
def _labels_of_outputs(y: ToLabel1D2D) -> None: ...
def _labels_or_indicator(y: ToLabel1DOrIndicator) -> None: ...
def _names(feature_names: ToStr1D) -> None: ...
def _categories(X: ToCategory2D) -> None: ...
def _category_of_each_feature(drop: ToCategory1D) -> None: ...
def _sparse(X: Sparse) -> None: ...
def _data(X: onp.ToFloat2D | Sparse) -> None: ...
def _targets(y: ToFloat1D2D) -> None: ...
def _estimator(estimator: Estimator) -> None: ...
def _scorer_name(scoring: ScorerName) -> None: ...
def _scorer(scoring: ScorerCallable) -> None: ...

X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
y_str: onp.Array1D[np.str_]
y_object: onp.Array1D[np.object_]
y_complex: onp.Array1D[np.complex128]
X_str: onp.Array2D[np.str_]
X_object: onp.Array2D[np.object_]
names_only: list[str]
rows_of_names: list[list[str]]

X_csr_matrix: sp.csr_matrix[np.float64]
X_coo_array: sp.coo_array[np.float32]
# without a known format or dtype
X_sparse_matrix: sp.spmatrix
X_sparse_array: sp.sparray

###
# Bool

_flag(True)
_flag(np.True_)
_flag(np.bool(False))
# e.g. the result of a comparison, or of `np.any`
_flag(np.float64(0.5) > 0)
_flag(np.any(X > 0.5))

# an integer is not a flag
_flag(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_flag(np.int64(1))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_flag("yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_flag(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# Int

_integer(100)
_integer(True)
_integer(np.int64(100))
_integer(np.uint8(100))
# e.g. the number of samples, or the result of `np.argmax` or of `np.count_nonzero`
_integer(len(y))
_integer(X.shape[0])
_integer(np.argmax(y))
_integer(np.count_nonzero(y))

_integer(1.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_integer(np.float64(1.0))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# a `bool` is an integer, but a `np.bool` is not
_integer(np.True_)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_integer("100")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_integer(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# Float

_number(1e-4)
_number(np.float64(1e-4))
_number(np.float32(1e-4))
# the integers are real numbers as well
_number(1)
_number(np.int64(1))
# e.g. the result of `np.mean`
_number(np.mean(X))

_number(np.True_)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_number(1j)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_number(np.complex128(1))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_number("1e-4")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_number(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the two together, like `verbose`

_verbose(0)
_verbose(True)
_verbose(np.int64(2))
_verbose(np.True_)

_verbose(1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_verbose("high")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ToRandomState

_random_state(None)
_random_state(0)
_random_state(np.int64(42))
_random_state(np.random.RandomState(0))

# scikit-learn does not accept the generators of numpy
_random_state(np.random.default_rng(0))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_random_state(0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_random_state("0")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# Label

_label(1)
_label(0.5)
_label(True)
_label("spam")
_label(np.int64(1))
_label(np.float32(0.5))
_label(np.True_)
_label(np.str_("spam"))

_label(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_label(b"spam")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_label(1j)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_label(["spam"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ToLabel1D

_labels(y)
_labels(y_str)
_labels(y_object)
_labels(y > 0)
_labels([0, 1, 1])
_labels((0, 1, 1))
_labels([True, False, True])
_labels(["spam", "ham", "spam"])
_labels(["spam", 0, "ham"])
_labels(range(3))

_labels(y_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels([[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels([0, None, 1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels(0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ToLabel1D2D

_labels_of_outputs(y)
_labels_of_outputs(y_str)
_labels_of_outputs(y_object)
_labels_of_outputs([0, 1, 1])
_labels_of_outputs(("spam", "ham", "spam"))
_labels_of_outputs(range(3))
# with several outputs, there is a row for each sample, and a column for each output
_labels_of_outputs(X > 0.5)
_labels_of_outputs([[0, 1], [1, 1]])
_labels_of_outputs([["spam", "yes"], ["ham", "no"]])
_labels_of_outputs([y_str, y_str])
# the rows of a list can hold different kinds of labels
_labels_of_outputs([[0, 1.0], [1, 1]])
_labels_of_outputs([["spam", 1], ["ham", 0]])
# NOTE: A list that mixes labels and rows is accepted as well, see the note in `sklearn-stubs/_typing.pyi`.
_labels_of_outputs(["spam", ["ham", "spam"]])

# there are at most two dimensions
_labels_of_outputs([[[0, 1]]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_of_outputs(y_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_of_outputs([0, None, 1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_of_outputs([[0, None], [1, 1]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_of_outputs(X_csr_matrix)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_of_outputs(0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_of_outputs(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ToLabel1DOrIndicator

_labels_or_indicator(y)
_labels_or_indicator(y_str)
_labels_or_indicator(y_object)
_labels_or_indicator([0, 1, 1])
_labels_or_indicator([True, False, True])
_labels_or_indicator(["spam", "ham", "spam"])
_labels_or_indicator(range(3))
# a label indicator matrix has a row for each sample, and a column for each label
_labels_or_indicator(X > 0.5)
_labels_or_indicator([[0, 1], [1, 1]])
_labels_or_indicator([[True, False], [True, True]])
_labels_or_indicator([y, y])
# the rows of a list can hold different kinds of numbers
_labels_or_indicator([[0, 1.0], [1, 1]])
_labels_or_indicator([[0, 1], [True, False]])
# NOTE: A list that mixes labels and rows is accepted as well, see the note in `sklearn-stubs/_typing.pyi`.
_labels_or_indicator([0, [1, 1]])

# the labels of an indicator matrix are numbers, and there are at most two dimensions
_labels_or_indicator([["spam", "ham"], ["ham", "spam"]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_or_indicator([[[0, 1]]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_or_indicator(y_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_or_indicator([0, None, 1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_or_indicator(X_csr_matrix)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_or_indicator(0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_or_indicator(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ToStr1D

_names(["a", "b"])
_names(("a", "b"))
_names(y_str)
_names(y_object)

# the names are documented as strings, which scikit-learn itself does not check
_names([0, 1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_names([["a"], ["b"]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_names(y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_names(0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_names(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ToCategory2D

# a dataframe, e.g. of pandas: it is not an array, but it can be converted to one
class _DataFrame:
    def __len__(self, /) -> int: ...
    def __array__(self, /) -> onp.Array2D[np.object_]: ...

df: _DataFrame

_categories(X)
_categories(X_str)
_categories(X_object)
_categories(df)
_categories([["cat", "big"], ["dog", "small"]])
_categories([("cat", "big"), ("dog", "small")])
_categories((("cat", "big"), ("dog", "small")))
_categories([y_str, y_str])
_categories([range(2), range(2)])
# a row can hold text, numbers, or nothing
_categories([["cat", 1], ["dog", 2.5]])
_categories([["cat", None], ["dog", "small"]])
_categories(rows_of_names)

# one list of text has one dimension, and a `str` is not a row
_categories(["cat", "dog"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_categories(names_only)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_categories("cat")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_categories([0, 1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_categories([{"pet": "cat"}, {"pet": "dog"}])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_categories(X_csr_matrix)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_categories(0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_categories(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ToCategory1D

_category_of_each_feature(["cat", "big"])
_category_of_each_feature(("cat", 1))
_category_of_each_feature(["cat", None])
_category_of_each_feature(names_only)
_category_of_each_feature(y_str)
_category_of_each_feature(y_object)
_category_of_each_feature(range(2))

_category_of_each_feature("cat")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_category_of_each_feature({"cat", "big"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_category_of_each_feature({"pet": "cat"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_category_of_each_feature(X_csr_matrix)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_category_of_each_feature(0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_category_of_each_feature(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# Sparse

_sparse(X_csr_matrix)
_sparse(X_coo_array)
_sparse(X_sparse_matrix)
_sparse(X_sparse_array)
_sparse(sp.csr_matrix(X))
_sparse(sp.csc_array(X))

_sparse(X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sparse([[0.5, 1.5]])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sparse(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# an array-like or a sparse matrix

_data(X)
_data([[0.5, 1.5], [2.5, 3.5]])
_data([[0, 1], [2, 3]])
_data(X_csr_matrix)
_data(X_coo_array)
_data(X_sparse_matrix)
_data(sp.csr_array(X))

# the data has two dimensions, and it is numeric
_data([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_data([["a", "b"]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_data(y_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_data(0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_data(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ToFloat1D2D

_targets(y)
_targets(X)
_targets([0.5, 1.5])
_targets((0, 1, 1))
_targets(range(3))
_targets([[0.5, 1.5], [2.5, 3.5]])
_targets([y, y])
# the rows of a list can hold different kinds of numbers
_targets([[0.5, 1.5], [0, 1]])
_targets([[0.5, 1], [-1, 1], [7, -6]])
# NOTE: A list that mixes numbers and rows is accepted as well, see the note in `sklearn-stubs/_typing.pyi`.
_targets([0.5, [1.5, 2.5]])

# there are at most two dimensions, and the values are numeric
_targets([[[0.5, 1.5]]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_targets(["a", "b"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_targets([["a", "b"]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_targets(y_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_targets(X_csr_matrix)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_targets(0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_targets(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# Estimator

# an estimator of scikit-learn inherits from `BaseEstimator`
class _Regressor(RegressorMixin, BaseEstimator):
    def fit(self, /, X: onp.ToFloat2D, y: onp.ToFloat1D) -> Self: ...

# but it does not have to: all that is needed is the method, whatever its parameters are
class _FitsWithWeights:
    def fit(self, /, X: onp.ToFloat2D, y: onp.ToFloat1D, sample_weight: onp.ToFloat1D | None = None) -> Self: ...

class _FitsWithoutTargets:
    def fit(self, /, X: onp.ToFloat2D) -> None: ...

class _OnlyPredicts:
    def predict(self, /, X: onp.ToFloat2D) -> onp.Array1D[np.float64]: ...

regressor: _Regressor
# an estimator that is only known as a `BaseEstimator`, like an item of a list of several estimators is for mypy
any_estimator: BaseEstimator
mixin: RegressorMixin

_estimator(regressor)
_estimator(_FitsWithWeights())
_estimator(_FitsWithoutTargets())
# NOTE: `BaseEstimator` itself has no `fit`, but such a value is assumed to have one, see `sklearn-stubs/_typing.pyi`.
_estimator(any_estimator)

_estimator(_OnlyPredicts())  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# a mixin alone is not an estimator
_estimator(mixin)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_estimator(X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_estimator("regressor")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_estimator(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ScorerName

_scorer_name("accuracy")
_scorer_name("neg_mean_squared_error")
_scorer_name("roc_auc_ovr_weighted")
# these are all of them: what `sklearn.metrics.get_scorer_names` returns
all_scorer_names: list[ScorerName] = [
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

# the name of a metric is not always the name of its scorer
_scorer_name("mean_squared_error")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_scorer_name("f1_score")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_scorer_name("acuracy")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_scorer_name("Accuracy")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# a `str` that is not known to be one of the names
_scorer_name(str(y_str[0]))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_scorer_name(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ScorerCallable

def _score(estimator: BaseEstimator, X: onp.ToFloat2D, y: onp.ToFloat1D) -> float: ...
def _scores(estimator: BaseEstimator, X: onp.ToFloat2D, y: onp.ToFloat1D) -> dict[str, float]: ...
def _score_with_weights(
    estimator: BaseEstimator, X: onp.ToFloat2D, y: onp.ToFloat1D, sample_weight: onp.ToFloat1D | None = None
) -> float: ...
def _score_without_targets(estimator: BaseEstimator, X: onp.ToFloat2D, y: None = None, **metadata: object) -> np.float64: ...
def _score_data_only(estimator: BaseEstimator, X: onp.ToFloat2D) -> float: ...
def _metric(y_true: onp.ToFloat1D, y_pred: onp.ToFloat1D) -> float: ...
def _metric_with_weights(
    y_true: onp.ToFloat1D, y_pred: onp.ToFloat1D, *, sample_weight: onp.ToFloat1D | None = None
) -> float: ...

_scorer(_score)
_scorer(_scores)
_scorer(_score_with_weights)
_scorer(_score_without_targets)
_scorer(lambda estimator, X, y: 0.5)

# a scorer is called with the estimator, the data and the targets
_scorer(_score_data_only)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_scorer(lambda estimator, X: 0.5)  # type: ignore[arg-type, misc]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# a metric is not a scorer: it has to be turned into one with `make_scorer`
_scorer(_metric)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_scorer(_metric_with_weights)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_scorer("accuracy")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_scorer(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# An estimator stores its parameters as they are, so its attributes are annotated in the same way. These can be used like
# the numbers of Python.

max_iter: Int
tol: Float
copy: Bool

assert_type(range(max_iter), range)
assert_type([0.5] * max_iter, list[float])
assert_type(int(max_iter), int)
assert_type(float(tol), float)
assert_type(bool(copy), bool)
assert_type(f"{max_iter} iterations, tol={tol:.3g}", str)
