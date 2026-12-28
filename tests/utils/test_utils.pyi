from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

import sklearn.utils
from sklearn.base import BaseEstimator
from sklearn.utils import *

estimator: BaseEstimator
X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]

###
# A star-import brings all of the utilities: those that check the arguments of a function,

assert_type(as_float_array(X), onp.ArrayND[np.float32 | np.float64])
assert_type(assert_all_finite(X), None)
assert_type(check_X_y(X, y)[1].shape, tuple[int])
assert_type(check_array(X).shape, tuple[int, int])
assert_type(check_consistent_length(X, y), None)
assert_type(check_random_state(0), np.random.RandomState)
assert_type(check_scalar(1, "n_jobs", int), int)
assert_type(check_symmetric(X).shape, tuple[int, int])
assert_type(column_or_1d(y).shape, tuple[int])
assert_type(indexable(X, y), list[Any])

# those that select or change the data,
assert_type(_align_api_if_sparse(X), onp.Array2D[np.float64])
assert_type(_safe_indexing(X, [0, 1]), onp.Array2D[np.float64])
assert_type(resample(y), onp.Array1D[np.int64])
assert_type(safe_mask(X, y).shape, tuple[int])
assert_type(safe_sqr(X), onp.Array2D[np.float64])
assert_type(shuffle(y), onp.Array1D[np.int64])

# those that describe an estimator,
assert_type(ClassifierTags(), ClassifierTags)
assert_type(InputTags(), InputTags)
assert_type(RegressorTags(), RegressorTags)
assert_type(TargetTags(required=True), TargetTags)
assert_type(TransformerTags(), TransformerTags)
assert_type(Tags(estimator_type="classifier", target_tags=TargetTags(required=True)), Tags)
assert_type(get_tags(estimator), Tags)
assert_type(estimator_html_repr(estimator), str)
assert_type(all_estimators(), list[tuple[str, type[Any]]])

# and the other ones
assert_type(Bunch(a=1), Bunch)
assert_type(DataConversionWarning("A column-vector y was passed."), DataConversionWarning)
assert_type(compute_class_weight("balanced", classes=y, y=y).shape, tuple[int])
assert_type(compute_sample_weight("balanced", y).shape, tuple[int])
assert_type(deprecated("spam").extra, str)
assert_type(next(gen_batches(7, 3)), slice[int, int, None])
assert_type(next(gen_even_slices(7, 3)), slice[int, int, None])
assert_type(murmurhash3_32("spam"), int)
assert_type(metadata_routing.MetadataRouter(owner=estimator), metadata_routing.MetadataRouter)

# the same functions as attributes of the module
assert_type(sklearn.utils.check_random_state(0), np.random.RandomState)
assert_type(sklearn.utils.compute_sample_weight("balanced", y).shape, tuple[int])
assert_type(sklearn.utils.resample(y), onp.Array1D[np.int64])
assert_type(sklearn.utils.shuffle(X, y), list[Any])

# `sklearn.utils` imports some of its submodules, so they are available as attributes as well
assert_type(sklearn.utils.class_weight.compute_sample_weight("balanced", y).shape, tuple[int])
assert_type(sklearn.utils.discovery.all_displays(), list[tuple[str, type[Any]]])
assert_type(sklearn.utils.extmath.row_norms(X).shape, tuple[int])
assert_type(sklearn.utils.validation.check_is_fitted(estimator), None)

# a name that does not exist
sklearn.utils.resampel  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
