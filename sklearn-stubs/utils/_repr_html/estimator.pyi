from _typeshed import SupportsWrite
from collections.abc import Sequence
from typing import Any, Final, Literal, Self, overload

import numpy as np
import optype.numpy as onp

from .base import _IDCounter

type _Features = Sequence[str] | onp.Array1D[np.object_ | np.str_]

###

def _get_css_style() -> str: ...

_CONTAINER_ID_COUNTER: Final[_IDCounter] = ...
_CSS_STYLE: Final[str] = ...

class _VisualBlock:
    kind: Literal["serial", "parallel", "single"]
    # a single estimator if `kind="single"`, and a sequence of estimators or `_VisualBlock`s otherwise
    estimators: Any
    dash_wrapped: bool
    name_caption: str | None
    doc_link_label: str | None
    # a `str` if `kind="single"`, and a sequence of `str | None` otherwise
    names: Any
    # an arbitrary object if `kind="single"`, and a sequence of arbitrary objects otherwise
    name_details: Any

    @overload
    def __init__(
        self,
        /,
        kind: Literal["single"],
        estimators: object,
        *,
        names: str | None = None,
        name_details: object = None,
        name_caption: str | None = None,
        doc_link_label: str | None = None,
        dash_wrapped: bool = True,
    ) -> None: ...
    @overload
    def __init__(
        self,
        /,
        kind: Literal["serial", "parallel"],
        estimators: Sequence[object],
        *,
        names: Sequence[str | None] | None = None,
        name_details: Sequence[object] | None = None,
        name_caption: str | None = None,
        doc_link_label: str | None = None,
        dash_wrapped: bool = True,
    ) -> None: ...
    def _sk_visual_block_(self, /) -> Self: ...

def _write_label_html(
    out: SupportsWrite[str],
    params: str,
    attrs: str,
    name: str,
    name_details: object,
    name_caption: str | None = None,
    doc_link_label: str | None = None,
    features: _Features | None = None,
    outer_class: str = "sk-label-container",
    inner_class: str = "sk-label",
    open: bool = False,
    doc_link: str = "",
    is_fitted_css_class: str = "",
    is_fitted_icon: str = "",
    param_prefix: str = "",
) -> None: ...
def _get_visual_block(estimator: object) -> _VisualBlock: ...
def _write_estimator_html(
    out: SupportsWrite[str],
    estimator: object,
    estimator_label: str | None,
    estimator_label_details: object,
    is_fitted_css_class: str,
    is_fitted_icon: str = "",
    first_call: bool = False,
    param_prefix: str = "",
) -> None: ...
def estimator_html_repr(estimator: object) -> str: ...
