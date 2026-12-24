from typing import Any, assert_type

from sklearn.base import BaseEstimator
from sklearn.utils._repr_html.fitted_attributes import AttrsDict, _fitted_attr_html_repr, _read_fitted_attr

estimator: BaseEstimator

attrs = AttrsDict(fitted_attrs={"n_features_in_": {"type_name": "int", "value": 2}}, estimator_class=BaseEstimator)
assert_type(attrs, AttrsDict)
assert_type(AttrsDict(), AttrsDict)
assert_type(AttrsDict(fitted_attrs=None, estimator_class=None, doc_link="https://scikit-learn.org"), AttrsDict)
assert_type(estimator._get_fitted_attr_html(), AttrsDict)
assert_type(estimator._get_fitted_attr_html(doc_link="https://scikit-learn.org"), AttrsDict)

assert_type(attrs.estimator_class, type[object] | None)
assert_type(attrs.doc_link, str)

# a `collections.UserDict`
assert_type(attrs["n_features_in_"], dict[str, Any])
assert_type(attrs["n_features_in_"]["type_name"], Any)
assert_type(attrs.data, dict[str, dict[str, Any]])
assert_type(len(attrs), int)

# the HTML representation
assert_type(attrs._html_repr(), str)
assert_type(attrs._repr_html_(), str)
assert_type(attrs._repr_html_inner(), str)
assert_type(_fitted_attr_html_repr(attrs), str)
assert_type(_read_fitted_attr([1, 2, 3]), str)

AttrsDict({"n_features_in_": {"type_name": "int", "value": 2}})  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
AttrsDict(fitted_attrs={"n_features_in_": 2})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]
_fitted_attr_html_repr({"n_features_in_": {"type_name": "int", "value": 2}})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
