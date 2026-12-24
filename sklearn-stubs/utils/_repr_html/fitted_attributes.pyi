from collections import UserDict
from collections.abc import Mapping
from typing import Any

from .base import ReprHTMLMixin

def _read_fitted_attr(value: object) -> str: ...
def _fitted_attr_html_repr(fitted_attributes: AttrsDict) -> str: ...

# NOTE: Each value is a `dict` with the keys "type_name" and "value", and also "shape" and "dtype" in case of an array.
class AttrsDict(ReprHTMLMixin, UserDict[str, dict[str, Any]]):
    _html_repr = _fitted_attr_html_repr

    estimator_class: type[object] | None
    doc_link: str

    def __init__(
        self,
        /,
        *,
        fitted_attrs: Mapping[str, dict[str, Any]] | None = None,
        estimator_class: type[object] | None = None,
        doc_link: str = "",
    ) -> None: ...
