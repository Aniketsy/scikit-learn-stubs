from io import StringIO
from types import MethodType
from typing import Any, Literal, assert_type, override

import numpy as np
import optype.numpy as onp

from sklearn import utils
from sklearn.base import BaseEstimator
from sklearn.utils import estimator_html_repr
from sklearn.utils._repr_html.base import ReprHTMLMixin, _HTMLDocumentationLinkMixin, _IDCounter
from sklearn.utils._repr_html.common import generate_link_to_param_doc, get_docstring, scrape_estimator_docstring
from sklearn.utils._repr_html.estimator import (
    _CONTAINER_ID_COUNTER,
    _CSS_STYLE,
    _VisualBlock,
    _get_css_style,
    _get_visual_block,
    _write_estimator_html,
    _write_label_html,
)

# a meta-estimator with a custom diagram
class _Pipeline(BaseEstimator):
    steps: list[BaseEstimator]

    def _sk_visual_block_(self) -> _VisualBlock: ...

class _Displayable(ReprHTMLMixin):
    def _html_repr(self) -> str: ...

class _Linkable(_HTMLDocumentationLinkMixin):
    # subclasses can implement this as a method
    @override
    def _doc_link_url_param_generator(self) -> dict[str, str]: ...

def _doc_link_params(estimator: BaseEstimator) -> dict[str, str]: ...

estimator: BaseEstimator
pipeline: _Pipeline
out: StringIO
feature_names: onp.Array1D[np.object_]

###
# estimator_html_repr

assert_type(estimator_html_repr(estimator), str)
assert_type(estimator_html_repr(pipeline), str)
assert_type(estimator_html_repr("passthrough"), str)
assert_type(estimator_html_repr(None), str)

estimator_html_repr()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

###
# _VisualBlock

single = _VisualBlock("single", estimator, names="estimator", name_details="BaseEstimator()")
serial = _VisualBlock("serial", [estimator, estimator], names=["a", "b"], name_details=["a", "b"], dash_wrapped=False)
parallel = _VisualBlock("parallel", (estimator, single), names=("a", None), name_details=([0, 1], slice(2, 4)))
assert_type(single, _VisualBlock)
assert_type(serial, _VisualBlock)
assert_type(parallel, _VisualBlock)
assert_type(_VisualBlock("single", None, names="None", name_details="None", name_caption="x", doc_link_label="y"), _VisualBlock)
assert_type(_VisualBlock("serial", [single, parallel]), _VisualBlock)

assert_type(single.kind, Literal["serial", "parallel", "single"])
assert_type(single.estimators, Any)
assert_type(single.names, Any)
assert_type(single.name_details, Any)
assert_type(single.name_caption, str | None)
assert_type(single.doc_link_label, str | None)
assert_type(single.dash_wrapped, bool)
assert_type(single._sk_visual_block_(), _VisualBlock)

_VisualBlock("nested", [estimator])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_VisualBlock("serial", estimator)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_VisualBlock("single", estimator, names=["estimator"])  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
_VisualBlock("serial", [estimator], "a")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

###
# the helper functions

assert_type(_get_css_style(), str)
assert_type(_CSS_STYLE, str)
assert_type(_CONTAINER_ID_COUNTER, _IDCounter)
assert_type(_get_visual_block(estimator), _VisualBlock)
assert_type(_get_visual_block("passthrough"), _VisualBlock)
assert_type(_write_label_html(out, "", "", "name", "details"), None)
assert_type(_write_label_html(out, "", "", "name", None, features=feature_names, open=True, doc_link="https://x.org"), None)
assert_type(_write_estimator_html(out, estimator, "label", "details", "fitted"), None)
assert_type(_write_estimator_html(out, estimator, None, None, "", is_fitted_icon="", first_call=True, param_prefix=""), None)

_write_label_html(b"", "", "", "name", "details")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_write_estimator_html(out, estimator, "label", "details")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

###
# _IDCounter

counter = _IDCounter("sk-container-id")
assert_type(counter, _IDCounter)
assert_type(counter.prefix, str)
assert_type(counter.count, int)
assert_type(counter.get_id(), str)

_IDCounter()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

###
# ReprHTMLMixin

displayable: _Displayable
assert_type(displayable._repr_html_(), str)
assert_type(displayable._repr_html_inner(), str)
assert_type(displayable._repr_mimebundle_(), dict[str, str])
assert_type(displayable._repr_mimebundle_(include=["text/html"]), dict[str, str])

###
# _HTMLDocumentationLinkMixin

linkable: _Linkable
assert_type(linkable._get_doc_link(), str)
assert_type(linkable._doc_link_module, str)
assert_type(linkable._doc_link_template, str)
assert_type(linkable._doc_link_url_param_generator(), dict[str, str])
assert_type(estimator._doc_link_url_param_generator, Any)
linkable._doc_link_module = "builtins"
linkable._doc_link_template = "https://address.local/{single_param}.html"
# or assign it to an instance, where `None` is the default
estimator._doc_link_url_param_generator = MethodType(_doc_link_params, estimator)
estimator._doc_link_url_param_generator = None
# the mixin can also be imported from `sklearn.utils`
assert_type(utils._HTMLDocumentationLinkMixin, type[_HTMLDocumentationLinkMixin])

###
# the docstring helpers

assert_type(generate_link_to_param_doc(BaseEstimator, "alpha", "https://scikit-learn.org"), str | None)
assert_type(generate_link_to_param_doc(None, "alpha", ""), str | None)
assert_type(get_docstring(BaseEstimator, "Parameters", "alpha"), str | None)
assert_type(get_docstring(None, "Attributes", "coef_"), str | None)
assert_type(scrape_estimator_docstring("Parameters")["Parameters"], Any)

get_docstring(estimator, "Parameters", "alpha")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
