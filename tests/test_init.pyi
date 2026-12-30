import logging
from typing import Any, assert_type

import sklearn
from sklearn import *
from sklearn.base import BaseEstimator
from sklearn.callback import ScoringMonitor
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import Bunch, Tags
from sklearn.utils.metadata_routing import MetadataRouter

estimator: BaseEstimator

###

assert_type(sklearn.__version__, str)
assert_type(sklearn.clone(estimator), BaseEstimator)
assert_type(sklearn.get_config()["assume_finite"], bool)
assert_type(sklearn.show_versions(), None)

# these are not in `__all__`, and are not documented
assert_type(sklearn.logger, logging.Logger)
assert_type(sklearn._submodules, list[str])
assert_type(sklearn.setup_module(sklearn), None)

# the submodules that `sklearn` imports itself are available without importing them
assert_type(sklearn.base.clone(estimator), BaseEstimator)
assert_type(sklearn.base.is_classifier(estimator), bool)
assert_type(sklearn.utils.Bunch(a=1), Bunch)
assert_type(sklearn.utils.get_tags(estimator), Tags)
assert_type(sklearn.utils.validation.has_fit_parameter(estimator, "sample_weight"), bool)
assert_type(sklearn.utils.metadata_routing.MetadataRouter(owner=estimator), MetadataRouter)

# and so are the submodules that are in `sklearn.__all__`, which are imported on their first use
assert_type(sklearn.exceptions.NotFittedError("This estimator is not fitted yet."), NotFittedError)
assert_type(sklearn.callback.ScoringMonitor(scoring_train="accuracy"), ScoringMonitor)
assert_type(sklearn.metrics.r2_score([3, -0.5, 2, 7], [2.5, 0.0, 2, 8]), float)
assert_type(sklearn.pipeline.Pipeline([("model", estimator)]), Pipeline)
assert_type(sklearn.preprocessing.StandardScaler(), StandardScaler)

# every name that is missing in the stub of `sklearn` itself is `Any`, which includes the names that do not exist
assert_type(sklearn.does_not_exist, Any)

# a star-import, as in scikit-learn's own `test_init.py`, brings the names of `__all__`
assert_type(clone(estimator), BaseEstimator)
assert_type(get_config()["assume_finite"], bool)
assert_type(set_config(assume_finite=True), None)
assert_type(show_versions(), None)
assert_type(exceptions.NotFittedError("This estimator is not fitted yet."), NotFittedError)
assert_type(callback.ScoringMonitor(scoring_train="accuracy"), ScoringMonitor)
assert_type(metrics.r2_score([3, -0.5, 2, 7], [2.5, 0.0, 2, 8]), float)
assert_type(pipeline.Pipeline([("model", estimator)]), Pipeline)
assert_type(preprocessing.StandardScaler(), StandardScaler)
with config_context(assume_finite=True) as ctx:
    assert_type(ctx, None)

# and not the other ones
logger  # type: ignore[name-defined]  # pyright: ignore[reportUndefinedVariable]  # pyrefly: ignore[unknown-name]
