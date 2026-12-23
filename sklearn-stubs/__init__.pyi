from _typeshed import Incomplete
from typing import Final

from ._config import config_context, get_config, set_config

__all__ = ["config_context", "get_config", "set_config"]

__version__: Final[str] = ...

# Marks this stub as incomplete, so that the names that aren't stubbed yet resolve to `Any`.
# TODO: remove this (and the "partial" marker in `wheel-data/`) once all of scikit-learn is stubbed
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
