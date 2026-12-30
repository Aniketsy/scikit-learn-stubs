from _typeshed import Incomplete

from ._data import MinMaxScaler, StandardScaler

__all__ = ["MinMaxScaler", "StandardScaler"]

# Marks this stub as incomplete, so that the names that aren't stubbed yet resolve to `Any`.
# TODO: remove this once all of `sklearn.preprocessing` is stubbed
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
