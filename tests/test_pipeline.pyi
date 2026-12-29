from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal, Self, assert_type, override

import numpy as np
import optype.numpy as onp

import sklearn.pipeline
from sklearn._typing import Bool
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin, clone
from sklearn.callback import CallbackContext, CallbackSupportMixin
from sklearn.pipeline import *
from sklearn.utils import Bunch, Tags
from sklearn.utils._repr_html.estimator import _VisualBlock
from sklearn.utils.metadata_routing import MetadataRouter
from sklearn.utils.metaestimators import _BaseComposition
from sklearn.utils.validation import _HasCache

class _Scaler(TransformerMixin, BaseEstimator):
    def fit(self, /, X: onp.ToFloat2D, y: object = None) -> Self: ...
    def transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

class _Model(ClassifierMixin, BaseEstimator):
    def fit(self, /, X: onp.ToFloat2D, y: onp.ToInt1D) -> Self: ...
    def predict(self, /, X: onp.ToFloat2D) -> onp.Array1D[np.int64]: ...

# an object with the interface of `joblib.Memory`
class _Memory:
    def cache(self, /, func: Callable[..., Any], ignore: list[str] | None = None) -> Callable[..., Any]: ...

X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
weights: onp.Array1D[np.float64]
texts: list[str]
index: int
np_index: np.int64
flag: bool

scaler: _Scaler
model: _Model
memory: _Memory
names: list[str]
input_names: tuple[str, ...]
feature_names: onp.Array1D[np.str_]
steps: list[tuple[str, Any]]
estimators: list[tuple[str, BaseEstimator]]
# this is not a `list[tuple[str, Any]]`, because lists are invariant
literal_steps: list[tuple[Literal["scale", "model"], BaseEstimator]]
# the last step of this one has all methods
pipe: Pipeline

###
# creating a pipeline

assert_type(Pipeline([("scale", _Scaler()), ("model", _Model())]), Pipeline)
assert_type(Pipeline(literal_steps), Pipeline)
assert_type(Pipeline((("scale", _Scaler()), ("model", _Model()))), Pipeline)
assert_type(Pipeline(steps=[("scale", "passthrough"), ("skip", None), ("model", _Model())]), Pipeline)
assert_type(Pipeline([("scale", scaler), ("inner", Pipeline(steps))]), Pipeline)
assert_type(Pipeline(steps, memory="cache", verbose=True), Pipeline)
assert_type(Pipeline(estimators, memory=memory, verbose=flag), Pipeline)
assert_type(Pipeline([(name, _Scaler()) for name in names], transform_input=None, memory=None, verbose=np.True_), Pipeline)
assert_type(Pipeline(steps, transform_input=["X_val"]), Pipeline)
assert_type(Pipeline(steps, transform_input=input_names), Pipeline)
assert_type(clone(pipe), Pipeline)

Pipeline()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
Pipeline(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Pipeline([scaler, model])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Pipeline(("scale", scaler), ("model", model))  # type: ignore[arg-type, call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count, bad-argument-type]
Pipeline(("scale", scaler))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Pipeline({"scale": scaler, "model": model})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Pipeline([(1, scaler)])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Pipeline([("scale", scaler, 1)])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Pipeline(steps, None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
Pipeline(steps, transform_input="X_val")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Pipeline(steps, transform_input=[1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Pipeline(steps, transform_input=(1,))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Pipeline(steps, transform_input={"X_val"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Pipeline(steps, memory=True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Pipeline(steps, memory=Path("cache"))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Pipeline(steps, verbose=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Pipeline(steps, verbose=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(pipe.steps, list[tuple[str, Any]])
assert_type(pipe.steps[-1][1].coef_, Any)
assert_type(pipe.steps.append(("last", model)), None)
assert_type(pipe.transform_input, list[str] | tuple[str, ...] | None)
assert_type(pipe.memory, str | _HasCache | None)
assert_type(pipe.verbose, Bool)

pipe.steps.append(model)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# it is a `BaseEstimator` that supports callbacks
composition: _BaseComposition = pipe
callback_support: CallbackSupportMixin = pipe

###
# selecting steps

assert_type(pipe[0], Any)
assert_type(pipe[-1].coef_, Any)
assert_type(pipe[index], Any)
assert_type(pipe[np_index], Any)
assert_type(pipe["model"].coef_, Any)
assert_type(pipe[:-1], Pipeline)
assert_type(pipe[1:], Pipeline)
assert_type(pipe[np_index:np_index], Pipeline)
assert_type(pipe[slice(0, 2)], Pipeline)
assert_type(len(pipe), int)
assert_type(pipe.named_steps, Bunch)
assert_type(pipe.named_steps.model.coef_, Any)
assert_type(pipe.named_steps["model"].coef_, Any)

pipe[None]  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[bad-index]
pipe[1.5]  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[bad-index]
pipe[0, 1]  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[bad-index]
pipe[::2]  # type: ignore[index]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[bad-index]
pipe["scale":]  # type: ignore[index]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[bad-index]
pipe[:"model"]  # type: ignore[index]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[bad-index]
pipe.named_steps = Bunch()  # type: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]  # pyrefly: ignore[read-only]

###
# fitting it, and using the last step

assert_type(pipe.fit(X, y), Pipeline)
assert_type(pipe.fit(X), Pipeline)
assert_type(pipe.fit(X=texts, y=names, model__sample_weight=None), Pipeline)
assert_type(pipe.fit(X, y).predict(X), onp.ArrayND[Any] | Any)
assert_type(pipe.fit_transform(X, y), Any)
assert_type(pipe.fit_transform(texts), Any)
assert_type(pipe.fit_transform(X, names, model__sample_weight=None), Any)
assert_type(pipe.fit_predict(X, y), onp.ArrayND[Any] | Any)
assert_type(pipe.fit_predict(texts), onp.ArrayND[Any] | Any)
assert_type(pipe.fit_predict(X, names, model__sample_weight=None), onp.ArrayND[Any] | Any)
assert_type(pipe.predict(texts), onp.ArrayND[Any] | Any)
assert_type(pipe.predict(X, return_std=True), onp.ArrayND[Any] | Any)
assert_type(pipe.predict_proba(texts), onp.Array2D[Any] | Any)
assert_type(pipe.predict_proba(X, copy=None), onp.Array2D[Any] | Any)
assert_type(pipe.predict_log_proba(texts), onp.Array2D[Any] | Any)
assert_type(pipe.predict_log_proba(X, copy=None), onp.Array2D[Any] | Any)
assert_type(pipe.decision_function(texts), onp.ArrayND[Any] | Any)
assert_type(pipe.decision_function(X, copy=None), onp.ArrayND[Any] | Any)
assert_type(pipe.score_samples(texts), onp.Array1D[Any] | Any)
assert_type(pipe.transform(texts), Any)
assert_type(pipe.transform(X, copy=None), Any)
assert_type(pipe.inverse_transform(texts), Any)
assert_type(pipe.inverse_transform(X, copy=None), Any)
assert_type(pipe.score(X), float)
assert_type(pipe.score(texts, names), float)
assert_type(pipe.score(X, y, weights), float)
assert_type(pipe.score(X, y, sample_weight=[0.5, 1, 1, 0.5], copy=None), float)

pipe.fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
pipe.fit(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
pipe.predict()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
pipe.predict(X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
pipe.score_samples(X, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
pipe.score(X, y, weights, None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# its other methods and attributes

assert_type(pipe.classes_, onp.Array1D[Any] | Any)
assert_type(pipe.n_features_in_, int)
assert_type(pipe.feature_names_in_, onp.Array1D[np.object_])
assert_type(pipe.get_feature_names_out(), onp.Array1D[np.object_])
assert_type(pipe.get_feature_names_out(["a", "b"]), onp.Array1D[np.object_])
assert_type(pipe.get_feature_names_out(feature_names), onp.Array1D[np.object_])
assert_type(pipe.get_feature_names_out(input_features=None), onp.Array1D[np.object_])
assert_type(pipe.get_params(), dict[str, Any])
assert_type(pipe.get_params(deep=flag), dict[str, Any])
assert_type(pipe.set_params(model__C=10, verbose=True), Pipeline)
assert_type(pipe.set_output(), Pipeline)
assert_type(pipe.set_output(transform="pandas"), Pipeline)
assert_type(pipe.set_output(transform="polars").set_output(transform=None), Pipeline)
assert_type(pipe.set_score_request(sample_weight=flag), Pipeline)
assert_type(pipe.set_score_request(sample_weight="weights"), Pipeline)
assert_type(pipe.set_score_request(sample_weight=None).set_score_request(), Pipeline)
assert_type(pipe.get_metadata_routing(), MetadataRouter)
assert_type(pipe.__sklearn_tags__(), Tags)
assert_type(pipe.__sklearn_is_fitted__(), bool)

pipe.get_params("yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe.set_params({"verbose": True})  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
pipe.set_output("pandas")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
pipe.set_output(transform="numpy")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe.set_score_request(True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
pipe.set_score_request(sample_weight=1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe.set_score_request(copy=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
pipe.get_feature_names_out(2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe.classes_ = y  # type: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]  # pyrefly: ignore[read-only]

###
# what a subclass can use and replace

class _Named(Pipeline):
    _parameter_constraints: dict[str, Any] = ...

    name: str

    def __init__(
        self, /, steps: list[tuple[str, Any]], *, name: str = "pipe", memory: str | None = None, verbose: bool = False
    ) -> None: ...
    @override
    def predict(self, /, X: onp.ToFloat2D, **params: Any) -> list[int]: ...
    # like in imbalanced-learn
    @override
    def _iter(
        self, /, with_final: bool = True, filter_passthrough: bool = True, filter_resample: bool = True
    ) -> filter[tuple[int, str, Any]]: ...

named: _Named
params: Mapping[str, object]
step_params: dict[str, Any]
routed_params: Bunch
context: CallbackContext

assert_type(named.fit(X, y), _Named)
assert_type(named[:-1], _Named)
assert_type(named.set_params(name="other"), _Named)
assert_type(named.set_output(transform="default"), _Named)
assert_type(named.set_score_request(sample_weight=True), _Named)
assert_type(named.predict(X), list[int])

assert_type(Pipeline._parameter_constraints, dict[str, Any])
assert_type(pipe._validate_steps(), None)
assert_type(pipe._iter(), Iterator[tuple[int, str, Any]])
assert_type(pipe._iter(flag, flag), Iterator[tuple[int, str, Any]])
assert_type(pipe._iter(with_final=False, filter_passthrough=True), Iterator[tuple[int, str, Any]])
assert_type(pipe._final_estimator, Any)
assert_type(pipe._log_message(0), str | None)
assert_type(pipe._log_message(step_idx=1), str | None)
assert_type(pipe._check_method_params("fit", {"model__sample_weight": weights}), Bunch)
assert_type(pipe._check_method_params(method="predict", props=params, copy=None), Bunch)
assert_type(pipe._get_metadata_for_step(step_idx=index, step_params=step_params, all_params={"X_val": X}), dict[str, Any])
assert_type(pipe._fit(X, y, routed_params, {}, context), Any)
assert_type(pipe._fit(X=X, routed_params=routed_params, raw_params=step_params, callback_ctx=context), Any)
assert_type(pipe._can_transform(), bool)
assert_type(pipe._can_fit_transform(), bool)
assert_type(pipe._can_inverse_transform(), bool)
assert_type(pipe._sk_visual_block_(), _VisualBlock)

pipe._iter("yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._iter(True, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._log_message("scale")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._check_method_params("fit")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
pipe._check_method_params(1, {})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._check_method_params("fit", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._get_metadata_for_step(1, step_params, {"X_val": X})  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
pipe._get_metadata_for_step(step_idx="scale", step_params=step_params, all_params={"X_val": X})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._get_metadata_for_step(step_idx=1, step_params=None, all_params={"X_val": X})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._get_metadata_for_step(step_idx=1, step_params=step_params, all_params=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
pipe._fit(X, y, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._fit(X, y, routed_params, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._fit(X, y, routed_params, {}, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# make_pipeline

# an estimator does not have to inherit from `BaseEstimator`
class _FitsAndTransforms:
    def fit(self, /, X: onp.ToFloat2D, y: object = None) -> Self: ...
    def transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

transformer: TransformerMixin
classifier: ClassifierMixin
regressor: RegressorMixin
any_estimators: list[BaseEstimator]
# a type-checker does not always know that this text is "passthrough"
step_name: str

assert_type(make_pipeline(_Scaler(), _Model()), Pipeline)
assert_type(make_pipeline(_FitsAndTransforms(), pipe), Pipeline)
assert_type(make_pipeline("passthrough", None, model), Pipeline)
assert_type(make_pipeline(scaler if flag else "passthrough", step_name, model), Pipeline)
assert_type(make_pipeline(transformer, classifier), Pipeline)
assert_type(make_pipeline(transformer, regressor), Pipeline)
assert_type(make_pipeline(*any_estimators, model), Pipeline)
assert_type(make_pipeline(pipe[:-1], pipe[-1], pipe.named_steps.model), Pipeline)
assert_type(make_pipeline(scaler, model, memory="cache", transform_input=["X_val"], verbose=True), Pipeline)
assert_type(make_pipeline(scaler, model, memory=memory, transform_input=input_names, verbose=flag), Pipeline)
assert_type(make_pipeline(scaler, model, memory=None, transform_input=None, verbose=np.True_), Pipeline)

# the steps are not passed like to `Pipeline`: they get their names from their classes
make_pipeline(("scale", scaler), ("model", model))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline([scaler, model])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline({"scale": scaler, "model": model})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline(*steps)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline(steps=[scaler, model])  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
make_pipeline(scaler, model, True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline(scaler, model, X, y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline(scaler, model, memory=True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline(scaler, model, memory=Path("cache"))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline(scaler, model, transform_input="X_val")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline(scaler, model, transform_input=[1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline(scaler, model, transform_input=(1,))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline(scaler, model, transform_input={"X_val"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline(scaler, model, transform_input=True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline(scaler, model, verbose=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
make_pipeline(scaler, model, verbose=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the names of the module that aren't stubbed yet are `Any`

assert_type(sklearn.pipeline.does_not_exist, Any)
