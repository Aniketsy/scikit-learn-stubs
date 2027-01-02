from _typeshed import Incomplete

from ._data import MaxAbsScaler, MinMaxScaler, PowerTransformer, RobustScaler, StandardScaler, normalize
from ._encoders import OneHotEncoder, OrdinalEncoder
from ._function_transformer import FunctionTransformer
from ._label import LabelEncoder
from ._polynomial import PolynomialFeatures

__all__ = [
    "FunctionTransformer",
    "LabelEncoder",
    "MaxAbsScaler",
    "MinMaxScaler",
    "OneHotEncoder",
    "OrdinalEncoder",
    "PolynomialFeatures",
    "PowerTransformer",
    "RobustScaler",
    "StandardScaler",
    "normalize",
]

# Marks this stub as incomplete, so that the names that aren't stubbed yet resolve to `Any`.
# TODO: remove this once all of `sklearn.preprocessing` is stubbed
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
