from _typeshed import Incomplete
from typing import Final

# NOTE: `sklearn` imports from these two modules itself, so they are available as `sklearn.base` and `sklearn.utils` after an
# `import sklearn`, even though they are not in `__all__`.
from . import base as base, utils as utils
from ._config import config_context, get_config, set_config
from .base import clone

__all__ = ["clone", "config_context", "get_config", "set_config"]

__version__: Final[str] = ...

# Marks this stub as incomplete, so that the names that aren't stubbed yet resolve to `Any`.
# TODO: remove this (and the "partial" marker in `wheel-data/`) once all of scikit-learn is stubbed
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
