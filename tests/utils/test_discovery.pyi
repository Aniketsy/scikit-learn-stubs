from types import FunctionType
from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from sklearn.base import BaseEstimator
from sklearn.utils import all_estimators
from sklearn.utils.discovery import _MODULE_TO_IGNORE, _is_checked_function, all_displays, all_functions

X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
kinds: list[str]

###
# the names and the classes of the estimators

assert_type(all_estimators(), list[tuple[str, type[Any]]])
assert_type(all_estimators(None), list[tuple[str, type[Any]]])
assert_type(all_estimators("classifier"), list[tuple[str, type[Any]]])
assert_type(all_estimators("regressor"), list[tuple[str, type[Any]]])
assert_type(all_estimators("cluster"), list[tuple[str, type[Any]]])
assert_type(all_estimators(type_filter="transformer"), list[tuple[str, type[Any]]])
assert_type(all_estimators(["classifier", "regressor"]), list[tuple[str, type[Any]]])
assert_type(all_estimators(type_filter=kinds), list[tuple[str, type[Any]]])
# they can be created and fitted, which would be an error for a `type[BaseEstimator]`
assert_type(all_estimators("classifier")[0][1]().fit(X, y), Any)

all_estimators("clusterer")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
all_estimators(("classifier", "regressor"))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
all_estimators(BaseEstimator)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# and those of the displays and of the functions

assert_type(all_displays(), list[tuple[str, type[Any]]])
assert_type(all_functions(), list[tuple[str, FunctionType]])
assert_type(_is_checked_function(all_estimators), bool)
assert_type(_is_checked_function(item=np.sum), bool)
assert_type(_MODULE_TO_IGNORE, set[str])

all_displays("RocCurveDisplay")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
all_functions("accuracy_score")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
_is_checked_function()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
