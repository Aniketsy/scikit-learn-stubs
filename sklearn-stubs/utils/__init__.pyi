from _typeshed import Incomplete

from . import metadata_routing
from ._bunch import Bunch
from ._repr_html.base import _HTMLDocumentationLinkMixin as _HTMLDocumentationLinkMixin
from ._repr_html.estimator import estimator_html_repr
from ._tags import ClassifierTags, InputTags, RegressorTags, Tags, TargetTags, TransformerTags, get_tags
from .validation import (
    as_float_array,
    assert_all_finite,
    check_X_y,
    check_array,
    check_consistent_length,
    check_random_state,
    check_scalar,
    check_symmetric,
    column_or_1d,
    indexable,
)

__all__ = [
    "Bunch",
    "ClassifierTags",
    "InputTags",
    "RegressorTags",
    "Tags",
    "TargetTags",
    "TransformerTags",
    "as_float_array",
    "assert_all_finite",
    "check_X_y",
    "check_array",
    "check_consistent_length",
    "check_random_state",
    "check_scalar",
    "check_symmetric",
    "column_or_1d",
    "estimator_html_repr",
    "get_tags",
    "indexable",
    "metadata_routing",
]

# Marks this stub as incomplete, so that the names that aren't stubbed yet resolve to `Any`.
# TODO: remove this once all of `sklearn.utils` is stubbed
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
