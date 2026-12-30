from typing import Any, Self, assert_type, override

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

import sklearn
from sklearn.base import (
    BaseEstimator,
    BiclusterMixin,
    ClassNamePrefixFeaturesOutMixin,
    ClassifierMixin,
    ClusterMixin,
    DensityMixin,
    MetaEstimatorMixin,
    MultiOutputMixin,
    OneToOneFeatureMixin,
    OutlierMixin,
    RegressorMixin,
    TransformerMixin,
    _fit_context,
    clone,
    is_classifier,
    is_clusterer,
    is_outlier_detector,
    is_regressor,
)
from sklearn.utils import Tags
from sklearn.utils._repr_html.fitted_attributes import AttrsDict
from sklearn.utils._repr_html.params import ParamsDict
from sklearn.utils.metadata_routing import MetadataRequest, MetadataRouter

###
# Estimators like the ones that the users of scikit-learn write.

class _Classifier(ClassifierMixin, BaseEstimator):
    def __init__(self, alpha: float = 1.0) -> None: ...
    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X: onp.ToFloat2D, y: onp.ToInt1D, sample_weight: onp.ToFloat1D | None = None) -> Self: ...
    def predict(self, X: onp.ToFloat2D) -> onp.Array1D[np.intp]: ...
    # the signature of the method that scikit-learn generates at runtime
    @override
    def set_fit_request(self, *, sample_weight: bool | str | None = "$UNCHANGED$") -> Self: ...

class _Regressor(MultiOutputMixin, RegressorMixin, BaseEstimator):
    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self: ...
    def predict(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]: ...
    # the mixins accept overrides that are annotated differently
    @override
    def score(self, X: npt.ArrayLike, y: npt.ArrayLike, sample_weight: npt.ArrayLike | None = None) -> float: ...

class _Clusterer(ClusterMixin, BaseEstimator):
    labels_: onp.Array1D[np.int32]

    def fit(self, X: onp.ToFloat2D, y: None = None, sample_weight: onp.ToFloat1D | None = None) -> Self: ...

class _FastClusterer(_Clusterer):
    @override
    def fit_predict(self, X: onp.ToFloat2D, y: None = None, **kwargs: object) -> onp.Array1D[np.int32]: ...

# `fit_predict` and `fit_transform` are usually overridden without the `**kwargs`, like e.g. `KMeans` and `PCA` do
class _WeightedClusterer(_Clusterer):
    @override
    def fit_predict(
        self, X: onp.ToFloat2D, y: None = None, sample_weight: onp.ToFloat1D | None = None
    ) -> onp.Array1D[np.int32]: ...

class _Bicluster(BiclusterMixin, BaseEstimator):
    rows_: onp.Array2D[np.bool]
    columns_: onp.Array2D[np.bool]

class _Transformer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    def fit(self, X: onp.ToFloat2D, y: None = None, sample_weight: onp.ToFloat1D | None = None) -> Self: ...
    def transform(self, X: onp.ToFloat2D, copy: bool = False) -> onp.Array2D[np.float64]: ...
    def inverse_transform(self, X: onp.ToFloat2D, copy: bool = False) -> onp.Array2D[np.float64]: ...

class _PrefixTransformer(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator, auto_wrap_output_keys=None):
    _n_features_out: int

    @override
    def fit_transform(self, X: onp.ToFloat2D, y: None = None, **fit_params: object) -> onp.Array2D[np.float64]: ...

class _Decomposer(ClassNamePrefixFeaturesOutMixin, TransformerMixin, BaseEstimator):
    _n_features_out: int

    @override
    def fit_transform(self, X: onp.ToFloat2D, y: None = None) -> onp.Array2D[np.float64]: ...
    # the feature names can be annotated as an `ArrayLike`
    @override
    def get_feature_names_out(self, input_features: npt.ArrayLike | None = None) -> npt.NDArray[np.object_]: ...

class _Density(DensityMixin, BaseEstimator): ...

class _OutlierDetector(OutlierMixin, BaseEstimator):
    def fit(self, X: onp.ToFloat2D, y: None = None, sample_weight: onp.ToFloat1D | None = None) -> Self: ...
    def predict(self, X: onp.ToFloat2D) -> onp.Array1D[np.intp]: ...

class _LocalOutlierDetector(_OutlierDetector):
    @override
    def fit_predict(self, X: onp.ToFloat2D, y: None = None) -> onp.Array1D[np.intp]: ...

class _MetaEstimator(MetaEstimatorMixin, BaseEstimator):
    # routers return a `MetadataRouter`
    @override
    def get_metadata_routing(self) -> MetadataRouter: ...

def _doc_link_params(estimator: BaseEstimator) -> dict[str, str]: ...

# the attributes that customize the documentation link are overridden without annotations, like in scikit-learn's docs
class _Documented(BaseEstimator):
    _doc_link_module = "builtins"  # ruff: ignore[unannotated-assignment-in-stub]
    _doc_link_template = "https://address.local/{single_param}.html"  # ruff: ignore[unannotated-assignment-in-stub]
    _doc_link_url_param_generator = _doc_link_params

###

X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
weights: list[float]
# e.g. the result of `np.argmax`
best: np.intp

X_float32: onp.Array2D[np.float32]
X_complex: onp.Array2D[np.complex128]
X_csc_matrix: sp.csc_matrix[np.float64]
X_coo_array: sp.coo_array[np.float32]
X_complex_sparse: sp.csr_array[np.complex128]
# without a known format or dtype
X_sparse_matrix: sp.spmatrix
X_sparse_array: sp.sparray
X_dense_or_sparse: onp.ToFloat2D | sp.spmatrix | sp.sparray

classifier: _Classifier
regressor: _Regressor
clusterer: _Clusterer
fast_clusterer: _FastClusterer
weighted_clusterer: _WeightedClusterer
bicluster: _Bicluster
transformer: _Transformer
prefix_transformer: _PrefixTransformer
decomposer: _Decomposer
density: _Density
outlier_detector: _OutlierDetector
local_outlier_detector: _LocalOutlierDetector
meta_estimator: _MetaEstimator

###
# clone

assert_type(clone(classifier), _Classifier)
assert_type(clone(classifier, safe=False), _Classifier)
assert_type(clone([classifier, classifier]), list[_Classifier])
assert_type(clone((classifier, regressor)), tuple[_Classifier, _Regressor])
assert_type(clone({"a": transformer}), dict[str, _Transformer])
assert_type(sklearn.clone(regressor), _Regressor)

clone()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
clone(classifier, False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# BaseEstimator

assert_type(classifier.get_params(), dict[str, Any])
assert_type(classifier.get_params(deep=False), dict[str, Any])
assert_type(classifier.set_params(alpha=0.5), _Classifier)
assert_type(classifier.set_params(), _Classifier)
assert_type(classifier.__sklearn_clone__(), _Classifier)
assert_type(classifier.__sklearn_tags__(), Tags)
assert_type(classifier.__getstate__(), dict[str, Any])
assert_type(classifier.__setstate__({"alpha": 0.5}), None)
assert_type(classifier.__dir__(), list[str])  # ruff: ignore[unnecessary-dunder-call]
assert_type(repr(classifier), str)
assert_type(classifier.__repr__(100), str)  # ruff: ignore[unnecessary-dunder-call]
assert_type(classifier.__repr__(float("inf")), str)  # ruff: ignore[unnecessary-dunder-call]

assert_type(classifier._get_param_names(), list[str])
assert_type(_Classifier._get_param_names(), list[str])
assert_type(classifier._get_params_html(), ParamsDict)
assert_type(classifier._get_params_html(deep=False, doc_link="https://scikit-learn.org"), ParamsDict)
assert_type(classifier._get_fitted_attr_html(), AttrsDict)
assert_type(classifier._validate_params(), None)

classifier.set_params(0.5)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
classifier.get_params(deep="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
classifier.__repr__("700")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]  # ruff: ignore[unnecessary-dunder-call]

# the HTML representation
assert_type(classifier._html_repr(), str)
assert_type(classifier._repr_html_(), str)
assert_type(classifier._repr_html_inner(), str)
assert_type(classifier._repr_mimebundle_(), dict[str, str])
assert_type(classifier._repr_mimebundle_(include=None, exclude=None), dict[str, str])
assert_type(classifier._get_doc_link(), str)
assert_type(classifier._doc_link_module, str)
assert_type(classifier._doc_link_template, str)

# metadata routing
assert_type(classifier.get_metadata_routing(), MetadataRequest | MetadataRouter)
assert_type(classifier._get_metadata_request(), MetadataRequest)
assert_type(meta_estimator.get_metadata_routing(), MetadataRouter)
assert_type(classifier.set_fit_request(sample_weight=True), _Classifier)
assert_type(classifier.set_fit_request(), _Classifier)
assert_type(classifier.set_score_request(sample_weight="weights"), _Classifier)
assert_type(transformer.set_transform_request(copy=None).set_inverse_transform_request(copy=False), _Transformer)

# the `set_{method}_request` methods can be overridden with the actual signature
classifier.set_fit_request(True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
classifier.set_fit_request(weights=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# _fit_context

assert_type(classifier.fit(X, y), _Classifier)
assert_type(classifier.fit(X, y, sample_weight=weights), _Classifier)
assert_type(classifier.fit(X=X, y=y).predict(X), onp.Array1D[np.intp])

classifier.fit(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_fit_context(True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
_fit_context()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

###
# ClassifierMixin and RegressorMixin

assert_type(classifier.score(X, y), float)
assert_type(classifier.score(X, y, weights), float)
assert_type(classifier.score(X, y, sample_weight=None), float)
assert_type(regressor.score(X, y), float)
assert_type(regressor.score(X, [[1.0, 2.0], [3.0, 4.0]], sample_weight=weights), float)

classifier.score(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

###
# ClusterMixin and OutlierMixin

assert_type(clusterer.fit_predict(X), onp.Array1D[npc.integer])
assert_type(clusterer.fit_predict(X, None, sample_weight=weights), onp.Array1D[npc.integer])
assert_type(fast_clusterer.fit_predict(X), onp.Array1D[np.int32])
assert_type(weighted_clusterer.fit_predict(X, sample_weight=weights), onp.Array1D[np.int32])
assert_type(outlier_detector.fit_predict(X), onp.Array1D[npc.integer])
assert_type(outlier_detector.fit_predict(X, None, sample_weight=weights), onp.Array1D[npc.integer])
assert_type(local_outlier_detector.fit_predict(X), onp.Array1D[np.intp])

clusterer.fit_predict()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
outlier_detector.fit_predict()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
# an override defines which parameters are accepted
weighted_clusterer.fit_predict(X, groups=y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
local_outlier_detector.fit_predict(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# BiclusterMixin

assert_type(bicluster.biclusters_, tuple[onp.Array2D[np.bool], onp.Array2D[np.bool]])
assert_type(bicluster.get_indices(0), tuple[onp.Array1D[np.intp], onp.Array1D[np.intp]])
assert_type(bicluster.get_indices(best), tuple[onp.Array1D[np.intp], onp.Array1D[np.intp]])
assert_type(bicluster.get_shape(0), tuple[int, int])
assert_type(bicluster.get_shape(best), tuple[int, int])
# the submatrix has the dtype of the data
assert_type(bicluster.get_submatrix(0, X), onp.Array2D[np.float64])
assert_type(bicluster.get_submatrix(best, X), onp.Array2D[np.float64])
assert_type(bicluster.get_submatrix(i=0, data=X_float32), onp.Array2D[np.float32])
assert_type(bicluster.get_submatrix(0, X > 0.5), onp.Array2D[np.bool])
# which is not known for the nested sequences
assert_type(bicluster.get_submatrix(0, [[0.5, 1.5], [2.5, 3.5]]), onp.Array2D[npc.floating | npc.integer | np.bool])
assert_type(bicluster.get_submatrix(0, [[0, 1], [2, 3]]), onp.Array2D[npc.floating | npc.integer | np.bool])
assert_type(bicluster.get_submatrix(0, [X[0], X[1]]), onp.Array2D[npc.floating | npc.integer | np.bool])
# sparse data gives a sparse submatrix in the CSR format: a matrix for a matrix, and an array for an array
assert_type(bicluster.get_submatrix(0, X_csc_matrix), sp.csr_matrix[np.float64])
assert_type(bicluster.get_submatrix(0, X_coo_array), sp.csr_array[np.float32])
assert_type(bicluster.get_submatrix(0, sp.csr_matrix(X)), sp.csr_matrix[np.float64])
assert_type(bicluster.get_submatrix(0, sp.csr_array(X)), sp.csr_array[np.float64])
assert_type(bicluster.get_submatrix(best, X_sparse_matrix), sp.csr_matrix[Any])
assert_type(bicluster.get_submatrix(best, X_sparse_array), sp.csr_array[Any])
# data that is either dense or sparse
bicluster.get_submatrix(0, X_dense_or_sparse)

bicluster.get_indices("0")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
bicluster.get_indices(0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
bicluster.get_shape()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
bicluster.get_submatrix(0)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
bicluster.get_submatrix(0.5, X)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the data has two dimensions, and it is numeric
bicluster.get_submatrix(0, [0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
bicluster.get_submatrix(0, [["a", "b"]])  # type: ignore[list-item]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
bicluster.get_submatrix(0, X_complex)  # type: ignore[type-var]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
bicluster.get_submatrix(0, X_complex_sparse)  # type: ignore[type-var]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
bicluster.get_submatrix(0, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# TransformerMixin

assert_type(transformer.fit_transform(X), Any)
assert_type(transformer.fit_transform(X, y), Any)
assert_type(transformer.fit_transform(X, y, sample_weight=weights), Any)
assert_type(prefix_transformer.fit_transform(X), onp.Array2D[np.float64])
assert_type(decomposer.fit_transform(X), onp.Array2D[np.float64])

transformer.fit_transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
# an override defines which parameters are accepted
decomposer.fit_transform(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

assert_type(transformer.set_output(), _Transformer)
assert_type(transformer.set_output(transform=None), _Transformer)
assert_type(transformer.set_output(transform="default"), _Transformer)
assert_type(transformer.set_output(transform="pandas"), Any)
assert_type(transformer.set_output(transform="polars"), Any)

transformer.set_output("pandas")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
transformer.set_output(transform="numpy")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

class _InvalidTransformer(TransformerMixin, BaseEstimator, auto_wrap_output_keys="transform"): ...  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportGeneralTypeIssues]  # pyrefly: ignore[bad-argument-type]

###
# OneToOneFeatureMixin and ClassNamePrefixFeaturesOutMixin

assert_type(transformer.get_feature_names_out(), onp.Array1D[np.object_])
assert_type(transformer.get_feature_names_out(None), onp.Array1D[np.object_])
assert_type(transformer.get_feature_names_out(["a", "b"]), onp.Array1D[np.object_])
assert_type(transformer.get_feature_names_out(input_features=("a", "b")), onp.Array1D[np.object_])
assert_type(transformer.get_feature_names_out(transformer.get_feature_names_out()), onp.Array1D[np.object_])
assert_type(prefix_transformer.get_feature_names_out(), onp.Array1D[np.object_])
assert_type(prefix_transformer.get_feature_names_out(["a", "b"]), onp.Array1D[np.object_])
assert_type(decomposer.get_feature_names_out(["a", "b"]), npt.NDArray[np.object_])

transformer.get_feature_names_out([1, 2])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
prefix_transformer.get_feature_names_out(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# DensityMixin

assert_type(density.score(X), float)
assert_type(density.score(X, None), float)

###
# is_classifier, is_regressor, is_clusterer, and is_outlier_detector

assert_type(is_classifier(classifier), bool)
assert_type(is_regressor(regressor), bool)
assert_type(is_clusterer(clusterer), bool)
assert_type(is_outlier_detector(outlier_detector), bool)
assert_type(is_classifier(meta_estimator), bool)

# these require an estimator instance, and raise otherwise
is_classifier(_Classifier)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
is_regressor(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
is_clusterer("KMeans")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
is_outlier_detector()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
