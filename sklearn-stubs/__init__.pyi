from _typeshed import Incomplete
from typing import Final

# NOTE: `sklearn` imports from `base` and `utils` itself, so they are available as `sklearn.base` and `sklearn.utils` after an
# `import sklearn`, even though they are not in `__all__`. The submodules that are in `__all__`, like `exceptions`, are
# available as well: at runtime they are imported on their first use as `sklearn.<submodule>`.
from . import base as base, callback, exceptions, utils as utils
from ._config import config_context, get_config, set_config
from .base import clone

__all__ = ["callback", "clone", "config_context", "exceptions", "get_config", "set_config"]

__version__: Final[str] = ...

# Marks this stub as incomplete, so that the names that aren't stubbed yet resolve to `Any`.
# TODO: remove this (and the "partial" marker in `wheel-data/`) once all of scikit-learn is stubbed
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
