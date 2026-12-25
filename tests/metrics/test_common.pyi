from typing import Any, assert_type

import sklearn.metrics
from sklearn.metrics import *

y_true: list[float]
y_pred: list[float]

###
# A star-import brings the metrics that have been stubbed so far.

assert_type(d2_absolute_error_score(y_true, y_pred), float)
assert_type(d2_pinball_score(y_true, y_pred), float)
assert_type(d2_tweedie_score(y_true, y_pred), float)
assert_type(explained_variance_score(y_true, y_pred), float)
assert_type(max_error(y_true, y_pred), float)
assert_type(mean_absolute_error(y_true, y_pred), float)
assert_type(mean_absolute_percentage_error(y_true, y_pred), float)
assert_type(mean_gamma_deviance(y_true, y_pred), float)
assert_type(mean_pinball_loss(y_true, y_pred), float)
assert_type(mean_poisson_deviance(y_true, y_pred), float)
assert_type(mean_squared_error(y_true, y_pred), float)
assert_type(mean_squared_log_error(y_true, y_pred), float)
assert_type(mean_tweedie_deviance(y_true, y_pred), float)
assert_type(median_absolute_error(y_true, y_pred), float)
assert_type(r2_score(y_true, y_pred), float)
assert_type(root_mean_squared_error(y_true, y_pred), float)
assert_type(root_mean_squared_log_error(y_true, y_pred), float)

# the same functions as attributes of the module
assert_type(sklearn.metrics.r2_score(y_true, y_pred), float)
assert_type(sklearn.metrics.mean_squared_error(y_true, y_pred), float)

###
# The metrics that have not been stubbed yet are not included in a star-import.

accuracy_score  # type: ignore[name-defined]  # pyright: ignore[reportUndefinedVariable]  # pyrefly: ignore[unknown-name]

# they are `Any` if they are used as attributes of the module, and so is every other name that is missing
assert_type(sklearn.metrics.accuracy_score, Any)
assert_type(sklearn.metrics.does_not_exist, Any)
