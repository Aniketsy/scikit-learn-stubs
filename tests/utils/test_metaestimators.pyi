from abc import ABCMeta
from collections.abc import Callable, Mapping
from types import MethodType
from typing import Any, Self, assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import scipy.sparse as sp

from sklearn.base import BaseEstimator
from sklearn.utils._available_if import _AvailableIfDescriptor
from sklearn.utils._tags import Tags
from sklearn.utils.metaestimators import _BaseComposition, _safe_split, available_if
from sklearn.utils.validation import _estimator_has

# These say whether a method is available. They can return any value that is true or false.
def _check(obj: object, /) -> bool: ...
def _names(obj: object, /) -> list[str]: ...
def _no_argument() -> bool: ...

# something to decorate
def _function(obj: object, /, x: int, *, name: str = "") -> float: ...

class _MetaEstimator(BaseEstimator):
    estimator: Any

    def __init__(self, /, estimator: object) -> None: ...
    def _has_classes(self, /) -> bool: ...
    @available_if(_has_classes)
    def predict(self, /, X: onp.ToFloat2D, *, copy: bool = True) -> onp.Array1D[np.int64]: ...
    @available_if(_estimator_has("transform"))
    def transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...
    @available_if(lambda est: est.estimator)
    def partial_fit(self, /, X: onp.ToFloat2D, y: npt.ArrayLike | None = None) -> Self: ...

# a function can also be reused in another class
class _Reused(BaseEstimator):
    positive = available_if(_check)(_function)
    negative = available_if(check=_names)(_function)

# this is not an estimator
class _HelloIfEven:
    def __init__(self, /, x: int) -> None: ...
    def _x_is_even(self, /) -> bool: ...
    @available_if(_x_is_even)
    def say_hello(self, /) -> None: ...

meta: _MetaEstimator
reused: _Reused
hello: _HelloIfEven
X: onp.Array2D[np.float64]

###
# The decorated methods keep their type, although they are not always available.

assert_type(meta.predict(X), onp.Array1D[np.int64])
assert_type(meta.predict([[0.5, 1.5]], copy=False), onp.Array1D[np.int64])
assert_type(meta.transform(X=X), onp.Array2D[np.float64])
assert_type(meta.partial_fit(X, y=None), _MetaEstimator)
assert_type(meta.partial_fit(X).predict(X), onp.Array1D[np.int64])
assert_type(_MetaEstimator.predict(meta, X), onp.Array1D[np.int64])
assert_type(hello.say_hello(), None)
assert_type(_HelloIfEven.say_hello(hello), None)

assert_type(reused.positive(1, name="spam"), float)
assert_type(reused.negative(x=1), float)
assert_type(_Reused.positive(reused, 1), float)

meta.predict()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
meta.predict(X, False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
meta.predict(X, copies=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
hello.say_hello("spam")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
available_if()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
available_if(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
available_if("predict")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
available_if(_no_argument)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
available_if(_check, _check)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
available_if(_check)()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
available_if(_check)("predict")  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
reused.positive("spam")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the parentheses are needed
available_if(_function)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# what a decorated method is at runtime

descriptor: _AvailableIfDescriptor[Callable[[object, int], float]]

assert_type(descriptor.fn(meta, 1), float)
assert_type(descriptor.check(hello), object)
assert_type(descriptor.attribute_name, str)
assert_type(descriptor._check(meta, _MetaEstimator), None)
assert_type(descriptor._check(obj=hello, owner=_HelloIfEven), None)
assert_type(descriptor.__get__(meta, _MetaEstimator), MethodType)
assert_type(descriptor.__get__(hello, _HelloIfEven), MethodType)
assert_type(descriptor.__get__(None, _MetaEstimator)(meta, 1), float)
assert_type(descriptor.__get__(None, owner=_HelloIfEven)(hello, 1), float)
assert_type(descriptor.__get__(obj=None), Callable[[object, int], float])
assert_type(descriptor.__get__(None, None), Callable[[object, int], float])

assert_type(_AvailableIfDescriptor(_function, _check, "spam").fn(meta, 1, name="spam"), float)
assert_type(_AvailableIfDescriptor(fn=_function, check=_names, attribute_name="spam").attribute_name, str)
assert_type(_AvailableIfDescriptor(_HelloIfEven.say_hello, _HelloIfEven._x_is_even, "spam").fn(hello), None)

_AvailableIfDescriptor(_function, _check)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_AvailableIfDescriptor("spam", _check, "spam")  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
_AvailableIfDescriptor(_function, "spam", "spam")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_AvailableIfDescriptor(_function, _no_argument, "spam")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_AvailableIfDescriptor(_function, _check, _function)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_AvailableIfDescriptor(_function, _check, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
descriptor.check(meta, None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
descriptor._check(meta)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
descriptor._check(meta, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
descriptor._check(meta, "_MetaEstimator")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
descriptor.__get__()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
descriptor.__get__(None, "_MetaEstimator")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# an instance needs its class as well
descriptor.__get__(meta)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
descriptor.__get__(meta, None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
descriptor.__get__(meta, "_MetaEstimator")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# the base class of the estimators that have several estimators with a name

class _Pipeline(_BaseComposition):
    steps: list[tuple[str, Any]]

    def __init__(self, /, steps: list[tuple[str, Any]]) -> None: ...

pipe: _Pipeline
composition: _BaseComposition
params: Mapping[str, object]
steps: dict[str, BaseEstimator]

estimator: BaseEstimator = composition
metaclass: ABCMeta = _BaseComposition

assert_type(pipe._get_params("steps"), dict[str, Any])
assert_type(pipe._get_params("steps", False), dict[str, Any])
assert_type(composition._get_params(attr="steps", deep=True), dict[str, Any])
assert_type(pipe._set_params("steps"), _Pipeline)
assert_type(pipe._set_params("steps", steps=[("spam", meta)], spam__estimator=None), _Pipeline)
assert_type(composition._set_params("steps", **params), _BaseComposition)
assert_type(pipe._replace_estimator("steps", "spam", meta), None)
assert_type(pipe._replace_estimator("steps", "spam", None), None)
assert_type(composition._replace_estimator(attr="steps", name="spam", new_val="passthrough"), None)
assert_type(pipe._validate_names(["spam", "ham"]), None)
assert_type(pipe._validate_names(("spam", "ham")), None)
assert_type(pipe._validate_names(names=steps.keys()), None)
assert_type(pipe._check_estimators_are_instances([meta, "passthrough", None]), None)
assert_type(pipe._check_estimators_are_instances(estimators=iter([meta])), None)

# it is abstract
_BaseComposition()  # type: ignore[abstract]  # pyright: ignore[reportAbstractUsage]  # pyrefly: ignore[bad-instantiation]
pipe._get_params()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
pipe._get_params(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._get_params("steps", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._get_params("steps", "yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._set_params()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
pipe._set_params(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._replace_estimator("steps", "spam")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
pipe._replace_estimator(1, "spam", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._replace_estimator("steps", 1, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._validate_names()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
pipe._validate_names(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._validate_names([1, 2])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the names are used more than once
pipe._validate_names(iter(["spam", "ham"]))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pipe._check_estimators_are_instances()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
pipe._check_estimators_are_instances(meta)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the samples of a split, which stay the same kind of data

# a dataframe, e.g. of pandas: only its length is used here
class _DataFrame:
    def __len__(self, /) -> int: ...

# this is no estimator, but it has the tags of one
class _Tagged:
    def __sklearn_tags__(self, /) -> Tags: ...

y: onp.Array1D[np.int64]
names: list[str]
rows: list[list[float]]
df: _DataFrame
X_csr: sp.csr_array[np.float32]
X_csc: sp.csc_matrix[np.float64]
tagged: _Tagged
any_estimator: Any
X_any: Any
y_any: Any
any_indices: Any
train: onp.Array1D[np.intp]
test: onp.Array1D[np.intp]

assert_type(_safe_split(meta, X, y, train), tuple[onp.Array2D[np.float64], onp.Array1D[np.int64]])
assert_type(
    _safe_split(estimator=meta, X=X, y=y, indices=test, train_indices=train),
    tuple[onp.Array2D[np.float64], onp.Array1D[np.int64]],
)
assert_type(_safe_split(meta, X_csr, names, [0, 2], [1, 3]), tuple[sp.csr_array[np.float32], list[str]])
assert_type(_safe_split(tagged, X_csc, None, train, None), tuple[sp.csc_matrix[np.float64], None])
assert_type(_safe_split(meta, df, df, train), tuple[_DataFrame, _DataFrame])
assert_type(_safe_split(meta, rows, X_csr, [0]), tuple[list[list[float]], sp.csr_array[np.float32]])
assert_type(_safe_split(meta, names, X_csc, (0, 2)), tuple[list[str], sp.csc_matrix[np.float64]])
assert_type(_safe_split(any_estimator, X_any, y_any, any_indices), tuple[Any, Any])

_safe_split(meta, X, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_safe_split(meta, X, indices=train)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_safe_split(None, X, y, train)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_safe_split(hello, X, y, train)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_safe_split(meta, None, y, train)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
_safe_split(meta, 1, y, train)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
_safe_split(meta, X, 1, train)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
_safe_split(meta, X, y, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_safe_split(meta, X, y, [0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_safe_split(meta, X, y, test, "all")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_safe_split(meta, X, y, test, [0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
