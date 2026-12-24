from collections.abc import Callable
from typing import Any

class _IDCounter:
    prefix: str
    count: int

    def __init__(self, /, prefix: str) -> None: ...
    def get_id(self, /) -> str: ...

class _HTMLDocumentationLinkMixin:
    _doc_link_module: str
    # NOTE: This is a property at runtime, but subclasses are meant to be able to override it with a plain `str`.
    _doc_link_template: str
    # NOTE: This is `None` by default, and otherwise a `() -> Mapping[str, object]` whose result is unpacked as the keyword
    # arguments of `self._doc_link_template.format`. It is annotated as `Any`, because subclasses are meant to be able to
    # override it with a method, which pyrefly and ty would otherwise reject (the type of a mutable attribute is invariant).
    _doc_link_url_param_generator: Any

    def _get_doc_link(self, /) -> str: ...

# NOTE: Subclasses are expected to define a `_html_repr` method, i.e. a `(self) -> str`.
class ReprHTMLMixin:
    @property
    def _repr_html_(self, /) -> Callable[[], str]: ...
    def _repr_html_inner(self, /) -> str: ...
    def _repr_mimebundle_(self, /, **kwargs: object) -> dict[str, str]: ...
