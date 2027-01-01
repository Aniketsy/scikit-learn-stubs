from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Literal, assert_type, override

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

import sklearn.preprocessing._function_transformer
from sklearn._typing import Bool, ToStr1D
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.preprocessing import *
from sklearn.preprocessing._function_transformer import _identity
from sklearn.utils import Tags
from sklearn.utils._repr_html.estimator import _VisualBlock

# a dataframe, e.g. of pandas: it has a length, and can be converted to an array
class _DataFrame:
    def __len__(self, /) -> int: ...
    def __array__(self, /) -> onp.Array2D[Any]: ...

# functions for `func` and `inverse_func`: each takes the data, and the last three need an option as well
def _log(X: onp.Array2D[np.float64]) -> onp.Array2D[np.float64]: ...
def _exp(X: onp.Array2D[np.float64]) -> onp.Array2D[np.float64]: ...
def _lower(texts: list[str]) -> list[str]: ...
def _scale(X: onp.Array2D[np.float64], factor: float) -> onp.Array2D[np.float64]: ...
def _clip(X: onp.Array2D[np.float64], *, low: float, high: float = 9.0) -> onp.Array2D[np.float64]: ...
def _repeat(texts: list[str], times: int) -> list[str]: ...

# these two cannot be called with the data
def _no_data() -> onp.Array2D[np.float64]: ...
def _only_keywords(*, X: onp.Array2D[np.float64]) -> onp.Array2D[np.float64]: ...

# functions for `feature_names_out`: each takes the transformer and the names of the features, and returns the new names
def _names(transformer: FunctionTransformer, input_features: onp.Array1D[np.object_]) -> list[str]: ...
def _names_sequence(transformer: BaseEstimator, input_features: Sequence[str]) -> tuple[str, ...]: ...
def _names_array(transformer: object, input_features: onp.Array1D[np.object_] | None) -> onp.Array1D[np.str_]: ...

# these do not: they take one argument or three, or what they return is not a list of names
def _names_one(input_features: onp.Array1D[np.object_]) -> list[str]: ...
def _names_three(transformer: FunctionTransformer, input_features: onp.Array1D[np.object_], suffix: str) -> list[str]: ...
def _names_none(transformer: FunctionTransformer, input_features: onp.Array1D[np.object_]) -> None: ...
def _names_count(transformer: FunctionTransformer, input_features: onp.Array1D[np.object_]) -> int: ...
def _names_numbers(transformer: FunctionTransformer, input_features: onp.Array1D[np.object_]) -> list[int]: ...
def _names_lazy(transformer: FunctionTransformer, input_features: onp.Array1D[np.object_]) -> Iterator[str]: ...

X: onp.Array2D[np.float64]
rows: list[list[float]]
df: _DataFrame
X_csr: sp.csr_array[np.float64]
texts: list[str]
y: onp.Array1D[np.int64]
weights: onp.Array1D[np.float64]
names: list[str]
names_array: onp.Array1D[np.str_]
name: str
flag: bool
np_flag: np.bool
# the option of `_scale`: in a `dict`, and in a mapping that is not a `dict`
options: dict[str, float]
frozen_options: Mapping[str, float]
settings: dict[str, Any]
# a function of any kind, and one that can be missing
any_func: Callable[..., Any]
maybe_func: Callable[[Any], Any] | None

transformer: FunctionTransformer

###
# creating it: with a function, with its inverse as well, or with none (then the data stays as it is)

assert_type(FunctionTransformer(), FunctionTransformer)
assert_type(FunctionTransformer(_log), FunctionTransformer)
assert_type(FunctionTransformer(_log, _exp), FunctionTransformer)
assert_type(FunctionTransformer(func=_log, inverse_func=_exp), FunctionTransformer)
assert_type(FunctionTransformer(inverse_func=_exp), FunctionTransformer)
assert_type(FunctionTransformer(None, None), FunctionTransformer)
assert_type(FunctionTransformer(np.log1p, np.expm1), FunctionTransformer)
assert_type(FunctionTransformer(_lower), FunctionTransformer)
assert_type(FunctionTransformer(lambda X: X), FunctionTransformer)
assert_type(FunctionTransformer(any_func, any_func), FunctionTransformer)
assert_type(FunctionTransformer(maybe_func), FunctionTransformer)
assert_type(FunctionTransformer(**settings), FunctionTransformer)
assert_type(clone(transformer), FunctionTransformer)
assert_type(sklearn.preprocessing._function_transformer.FunctionTransformer(), FunctionTransformer)

transformer_bases: tuple[TransformerMixin, BaseEstimator] = (transformer, transformer)

# it is not generic: the result of `transform` depends on the function and on the data, so it is `Any`
FunctionTransformer[onp.Array2D[np.float64]]  # type: ignore[misc]  # pyright: ignore[reportInvalidTypeArguments]  # pyrefly: ignore[bad-specialization]

# a function is needed, and not its name or its result
FunctionTransformer("log1p")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(func=name)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer([_log])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, "expm1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, inverse_func=X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, [_exp])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, 1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the function is called with the data
FunctionTransformer(_no_data)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_only_keywords)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, _no_data)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the other parameters are keyword-only
FunctionTransformer(_log, _exp, True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
FunctionTransformer(function=_log)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
FunctionTransformer(_log, inverse=_exp)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
FunctionTransformer(_log, copy=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# its options

# `validate`: check the data first, and turn it into an array. `accept_sparse` then allows sparse data
FunctionTransformer(_log, validate=True)
FunctionTransformer(_log, validate=True, accept_sparse=True)
FunctionTransformer(_log, validate=flag, accept_sparse=np_flag)
FunctionTransformer(_log, validate=np_flag, accept_sparse=flag)
# `check_inverse`: try out in `fit` whether `inverse_func` is the inverse of `func`
FunctionTransformer(_log, _exp, check_inverse=False)
FunctionTransformer(_log, _exp, check_inverse=np_flag)

FunctionTransformer(_log, validate=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, validate=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, validate="array")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, accept_sparse=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, accept_sparse=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# unlike for `check_array`, this is not the name of a sparse format
FunctionTransformer(_log, accept_sparse="csr")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, accept_sparse=["csr", "csc"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, _exp, check_inverse=0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, _exp, check_inverse=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, _exp, check_inverse="warn")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# `kw_args` and `inv_kw_args`: the other arguments of the two functions, as a `dict`
FunctionTransformer(_scale, kw_args={"factor": 2.0})
FunctionTransformer(_scale, kw_args=options)
FunctionTransformer(_scale, _scale, kw_args={"factor": 2.0}, inv_kw_args={"factor": 0.5})
FunctionTransformer(_clip, kw_args={"low": 1.0, "high": 5.0})
FunctionTransformer(_log, kw_args=None, inv_kw_args=None)
# the data does not have to be an array: this function takes a list of texts, and returns one
FunctionTransformer(_repeat, kw_args={"times": 2})
# not reported: the stubs cannot know that `kw_args` has to hold the `factor`
assert_type(FunctionTransformer(_scale), FunctionTransformer)

FunctionTransformer(_scale, kw_args=[("factor", 2.0)])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_scale, kw_args=2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_scale, kw_args="factor")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_scale, kw_args={0: 2.0})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]
# scikit-learn only accepts a `dict` here, and no other mapping
FunctionTransformer(_scale, kw_args=frozen_options)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_scale, _scale, kw_args=options, inv_kw_args=frozen_options)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_scale, _scale, kw_args=options, inv_kw_args=[0.5])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_scale, _scale, kw_args=options, inv_kw_args={0: 0.5})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]

# `feature_names_out`: "one-to-one" keeps the names of the features, and a function returns the new names
FunctionTransformer(_log, feature_names_out="one-to-one")
FunctionTransformer(_log, feature_names_out=None)
FunctionTransformer(_log, feature_names_out=_names)
FunctionTransformer(_log, feature_names_out=_names_sequence)
FunctionTransformer(_log, feature_names_out=_names_array)
FunctionTransformer(_log, feature_names_out=lambda transformer, names: [f"log_{name}" for name in names])
# the function gets the transformer, so it can use what this one has learned
FunctionTransformer(_log, feature_names_out=lambda transformer, names: transformer.feature_names_in_)

FunctionTransformer(_log, feature_names_out="auto")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, feature_names_out=name)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, feature_names_out=True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the new names themselves are not accepted
FunctionTransformer(_log, feature_names_out=names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the function is called with the transformer and with the names
FunctionTransformer(_log, feature_names_out=_names_one)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, feature_names_out=_names_three)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, feature_names_out=lambda names: names)  # type: ignore[arg-type, misc]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type, implicit-any-lambda]
# scikit-learn does not check what the function returns. These run, but the result is not an array of names
FunctionTransformer(_log, feature_names_out=_names_none)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, feature_names_out=_names_count)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, feature_names_out=_names_numbers)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
FunctionTransformer(_log, feature_names_out=_names_lazy)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# its parameters, which it stores as they are

assert_type(transformer.func, Callable[..., Any] | None)
assert_type(transformer.inverse_func, Callable[..., Any] | None)
assert_type(transformer.validate, Bool)
assert_type(transformer.accept_sparse, Bool)
assert_type(transformer.check_inverse, Bool)
assert_type(transformer.feature_names_out, Callable[[FunctionTransformer, Any], ToStr1D] | Literal["one-to-one"] | None)
assert_type(transformer.kw_args, dict[str, Any] | None)
assert_type(transformer.inv_kw_args, dict[str, Any] | None)

# the stored function can be called with options
if transformer.func is not None:
    assert_type(transformer.func(X, out=None), Any)

transformer.function  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
transformer.func_  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# learning from the data: nothing is learned, but the parameters are checked, and the data if `validate` is true

assert_type(transformer.fit(X), FunctionTransformer)
assert_type(transformer.fit(X, y), FunctionTransformer)
assert_type(transformer.fit(X=X, y=None), FunctionTransformer)
assert_type(transformer.fit(rows), FunctionTransformer)
assert_type(transformer.fit(df), FunctionTransformer)
assert_type(transformer.fit(X_csr), FunctionTransformer)
# without `validate`, the data can be any object that the function accepts
assert_type(FunctionTransformer(_lower).fit(texts), FunctionTransformer)
# `y` is ignored, so it can be anything
assert_type(transformer.fit(X, texts), FunctionTransformer)

transformer.fit()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
transformer.fit(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
transformer.fit(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

assert_type(transformer.n_features_in_, int)
assert_type(transformer.feature_names_in_, onp.Array1D[np.object_])

# a scaler has this, a `FunctionTransformer` does not
transformer.n_samples_seen_  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# transforming the data: the result is what the function returns, so it is `Any`

assert_type(transformer.transform(X), Any)
assert_type(transformer.transform(rows), Any)
assert_type(transformer.transform(X=df), Any)
assert_type(transformer.transform(X_csr), Any)
assert_type(transformer.fit(X).transform(X), Any)
assert_type(transformer.fit_transform(X), Any)
assert_type(transformer.fit_transform(X, y), Any)
assert_type(transformer.fit_transform(X=df, y=None), Any)
assert_type(transformer.fit_transform(X, texts), Any)
assert_type(FunctionTransformer(_lower).transform(texts), Any)
assert_type(FunctionTransformer(_lower).fit_transform(texts), Any)

transformer.transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
transformer.transform(X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
transformer.transform(X, copy=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
transformer.fit_transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
transformer.fit_transform(X, y, weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
transformer.fit_transform(X, sample_weight=weights)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# transforming it back, with `inverse_func`

assert_type(transformer.inverse_transform(X), Any)
assert_type(transformer.inverse_transform(rows), Any)
assert_type(transformer.inverse_transform(X=df), Any)
assert_type(transformer.inverse_transform(transformer.transform(X)), Any)
assert_type(FunctionTransformer(_lower, _lower).inverse_transform(texts), Any)

transformer.inverse_transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
transformer.inverse_transform(X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
transformer.inverse_transform(X, copy=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# the names of the features

assert_type(transformer.get_feature_names_out(), onp.Array1D[np.object_])
assert_type(transformer.get_feature_names_out(None), onp.Array1D[np.object_])
assert_type(transformer.get_feature_names_out(names), onp.Array1D[np.object_])
assert_type(transformer.get_feature_names_out(input_features=names_array), onp.Array1D[np.object_])
assert_type(transformer.get_feature_names_out(("a", "b")), onp.Array1D[np.object_])
assert_type(transformer.get_feature_names_out(transformer.feature_names_in_), onp.Array1D[np.object_])
# not reported: this method only exists if `feature_names_out` is set
assert_type(FunctionTransformer(_log).get_feature_names_out(), onp.Array1D[np.object_])

transformer.get_feature_names_out(0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
transformer.get_feature_names_out([0, 1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
transformer.get_feature_names_out(names, names)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
transformer.get_feature_names_out(features=names)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# the output: the transformer is returned for a dataframe output as well, because its results are `Any` anyway

assert_type(transformer.set_output(), FunctionTransformer)
assert_type(transformer.set_output(transform=None), FunctionTransformer)
assert_type(transformer.set_output(transform="default"), FunctionTransformer)
assert_type(transformer.set_output(transform="pandas"), FunctionTransformer)
assert_type(transformer.set_output(transform="polars"), FunctionTransformer)
assert_type(transformer.set_output(transform="pandas").fit_transform(df), Any)

transformer.set_output("pandas")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
transformer.set_output(transform="numpy")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
transformer.set_output(output="pandas")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

###
# its other methods

assert_type(transformer.__sklearn_tags__(), Tags)
assert_type(transformer.__sklearn_is_fitted__(), bool)
assert_type(transformer.set_params(validate=True), FunctionTransformer)
assert_type(transformer.get_params(), dict[str, Any])

# it cannot be fitted in batches, and it is no model
transformer.partial_fit(X)  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
transformer.predict(X)  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

###
# what a subclass can use and replace

# a transformer with a fixed function, and with typed data
class _Doubler(FunctionTransformer):
    _parameter_constraints: dict[str, Any] = ...

    factor: float

    @override
    def transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...
    @override
    def fit_transform(self, /, X: onp.ToFloat2D, y: Any = None, **fit_params: Any) -> onp.Array2D[np.float64]: ...

# a function for `feature_names_out` that needs this subclass
def _names_doubler(transformer: _Doubler, input_features: onp.Array1D[np.object_]) -> list[str]: ...

doubler: _Doubler

assert_type(_Doubler(feature_names_out=_names_doubler), _Doubler)
assert_type(_Doubler(feature_names_out=_names), _Doubler)
assert_type(doubler.factor, float)
assert_type(doubler.transform(rows), onp.Array2D[np.float64])
assert_type(doubler.fit_transform(X), onp.Array2D[np.float64])
# what it inherits
assert_type(doubler.fit(X), _Doubler)
assert_type(doubler.inverse_transform(X), Any)
assert_type(doubler.get_feature_names_out(), onp.Array1D[np.object_])
assert_type(doubler.set_output(transform="pandas"), _Doubler)
assert_type(doubler.feature_names_out, Callable[[_Doubler, Any], ToStr1D] | Literal["one-to-one"] | None)
# the private methods that it can use
assert_type(doubler._transform(X), Any)
assert_type(doubler._transform(df), Any)
assert_type(doubler._transform(X, _log), Any)
assert_type(doubler._transform(X, None), Any)
assert_type(doubler._transform(X, _log, None), Any)
assert_type(doubler._transform(X, func=_scale, kw_args=options), Any)
assert_type(doubler._transform(X, _scale, frozen_options), Any)
assert_type(doubler._check_inverse_transform(X), None)
assert_type(doubler._check_inverse_transform(df), None)
assert_type(doubler._get_function_name(), str)
assert_type(doubler._sk_visual_block_(), _VisualBlock)
assert_type(FunctionTransformer._parameter_constraints, dict[str, Any])

# a plain `FunctionTransformer` is not what this function needs
FunctionTransformer(_log, feature_names_out=_names_doubler)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
doubler._transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
doubler._transform(X, "log")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
doubler._transform(X, _log, [("factor", 2.0)])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
doubler._check_inverse_transform()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

###
# the function that is used if `func` is missing: it returns the data as it is

assert_type(_identity(X), onp.Array2D[np.float64])
assert_type(_identity(texts), list[str])

_identity()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_identity(X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# this module is stubbed completely, so a name that is missing is an error

sklearn.preprocessing._function_transformer.does_not_exist  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
