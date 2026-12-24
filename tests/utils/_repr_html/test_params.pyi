from typing import Any, assert_type

from sklearn.base import BaseEstimator
from sklearn.utils._repr_html.params import ParamsDict, _params_html_repr, _read_params

estimator: BaseEstimator

params = ParamsDict(params={"alpha": 1.0, "fit_intercept": True}, non_default=("alpha",), estimator_class=BaseEstimator)
assert_type(params, ParamsDict)
assert_type(ParamsDict(), ParamsDict)
assert_type(ParamsDict(params=None, non_default=(), estimator_class=None, doc_link="https://scikit-learn.org"), ParamsDict)
assert_type(estimator._get_params_html(), ParamsDict)

assert_type(params.non_default, tuple[str, ...])
assert_type(params.estimator_class, type[object] | None)
assert_type(params.doc_link, str)

# a `collections.UserDict`
assert_type(params["alpha"], Any)
assert_type(params.data, dict[str, Any])
assert_type(list(params), list[str])
params["alpha"] = 0.5

# the HTML representation
assert_type(params._html_repr(), str)
assert_type(params._repr_html_(), str)
assert_type(params._repr_html_inner(), str)
assert_type(params._repr_mimebundle_(), dict[str, str])
assert_type(_params_html_repr(params), str)
assert_type(_read_params("alpha", 1.0, ("alpha",)), dict[str, str])
assert_type(_read_params("alpha", 1.0, params.non_default), dict[str, str])

ParamsDict({"alpha": 1.0})  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
ParamsDict(non_default=["alpha"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
ParamsDict(estimator_class=estimator)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_params_html_repr({"alpha": 1.0})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
