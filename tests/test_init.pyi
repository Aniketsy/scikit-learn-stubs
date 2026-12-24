from typing import Any, assert_type

import sklearn
from sklearn.base import BaseEstimator
from sklearn.callback import ScoringMonitor
from sklearn.exceptions import NotFittedError
from sklearn.utils import Bunch, Tags
from sklearn.utils.metadata_routing import MetadataRouter

estimator: BaseEstimator

###

assert_type(sklearn.__version__, str)
assert_type(sklearn.clone(estimator), BaseEstimator)
assert_type(sklearn.get_config()["assume_finite"], bool)

# the submodules that `sklearn` imports itself are available without importing them
assert_type(sklearn.base.clone(estimator), BaseEstimator)
assert_type(sklearn.base.is_classifier(estimator), bool)
assert_type(sklearn.utils.Bunch(a=1), Bunch)
assert_type(sklearn.utils.get_tags(estimator), Tags)
assert_type(sklearn.utils.metadata_routing.MetadataRouter(owner=estimator), MetadataRouter)

# and so are the submodules that are in `sklearn.__all__`, which are imported on their first use
assert_type(sklearn.exceptions.NotFittedError("This estimator is not fitted yet."), NotFittedError)
assert_type(sklearn.callback.ScoringMonitor(scoring_train="accuracy"), ScoringMonitor)

# everything that has not been stubbed yet is `Any`
assert_type(sklearn.show_versions, Any)
assert_type(sklearn.utils.check_array, Any)
