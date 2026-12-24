from collections import UserDict
from collections.abc import Container, Mapping
from typing import Any

from .base import ReprHTMLMixin

def _read_params(name: str, value: object, non_default_params: Container[str]) -> dict[str, str]: ...
def _params_html_repr(params: ParamsDict) -> str: ...

class ParamsDict(ReprHTMLMixin, UserDict[str, Any]):
    _html_repr = _params_html_repr

    non_default: tuple[str, ...]
    estimator_class: type[object] | None
    doc_link: str

    def __init__(
        self,
        /,
        *,
        params: Mapping[str, Any] | None = None,
        non_default: tuple[str, ...] = (),
        estimator_class: type[object] | None = None,
        doc_link: str = "",
    ) -> None: ...
