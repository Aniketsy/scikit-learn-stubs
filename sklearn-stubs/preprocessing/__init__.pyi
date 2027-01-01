from _typeshed import Incomplete

from ._data import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler
from ._encoders import OneHotEncoder, OrdinalEncoder
from ._label import LabelEncoder

__all__ = ["LabelEncoder", "MaxAbsScaler", "MinMaxScaler", "OneHotEncoder", "OrdinalEncoder", "RobustScaler", "StandardScaler"]

# Marks this stub as incomplete, so that the names that aren't stubbed yet resolve to `Any`.
# TODO: remove this once all of `sklearn.preprocessing` is stubbed
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
