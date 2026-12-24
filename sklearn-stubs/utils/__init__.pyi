from _typeshed import Incomplete

from . import metadata_routing
from ._bunch import Bunch
from ._repr_html.base import _HTMLDocumentationLinkMixin as _HTMLDocumentationLinkMixin
from ._repr_html.estimator import estimator_html_repr
from ._tags import ClassifierTags, InputTags, RegressorTags, Tags, TargetTags, TransformerTags, get_tags

__all__ = [
    "Bunch",
    "ClassifierTags",
    "InputTags",
    "RegressorTags",
    "Tags",
    "TargetTags",
    "TransformerTags",
    "estimator_html_repr",
    "get_tags",
    "metadata_routing",
]

# Marks this stub as incomplete, so that the names that aren't stubbed yet resolve to `Any`.
# TODO: remove this once all of `sklearn.utils` is stubbed
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
