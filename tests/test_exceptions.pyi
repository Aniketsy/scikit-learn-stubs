import warnings
from typing import Any, assert_type

import sklearn
from sklearn.base import BaseEstimator
from sklearn.exceptions import (
    ConvergenceWarning,
    DataConversionWarning,
    DataDimensionalityWarning,
    EfficiencyWarning,
    EstimatorCheckFailedWarning,
    FitFailedWarning,
    InconsistentVersionWarning,
    NotFittedError,
    PositiveSpectrumWarning,
    SkipTestWarning,
    UndefinedMetricWarning,
    UnsetMetadataPassedError,
)
from sklearn.utils import Bunch

estimator: BaseEstimator

###
# NotFittedError

not_fitted = NotFittedError("This estimator is not fitted yet.")
assert_type(not_fitted, NotFittedError)
assert_type(NotFittedError(), NotFittedError)
assert_type(not_fitted.args, tuple[Any, ...])
assert_type(str(not_fitted), str)

# it is both a `ValueError` and an `AttributeError`
value_error: ValueError = not_fitted
attribute_error: AttributeError = not_fitted

key_error: KeyError = not_fitted  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]

###
# the warnings that take a message, like every other warning

assert_type(ConvergenceWarning("The model did not converge."), ConvergenceWarning)
assert_type(DataConversionWarning("A column-vector y was passed."), DataConversionWarning)
assert_type(DataDimensionalityWarning("There are more components than features."), DataDimensionalityWarning)
assert_type(EfficiencyWarning("The input is not sorted."), EfficiencyWarning)
assert_type(FitFailedWarning("The estimator could not be fitted."), FitFailedWarning)
assert_type(SkipTestWarning("pandas is not installed."), SkipTestWarning)
assert_type(UndefinedMetricWarning("There are no positive samples."), UndefinedMetricWarning)
assert_type(PositiveSpectrumWarning("There are significant negative eigenvalues."), PositiveSpectrumWarning)
assert_type(ConvergenceWarning(), ConvergenceWarning)

# `FitFailedWarning` is the only one that is not a `UserWarning`
user_warnings: list[type[UserWarning]] = [
    ConvergenceWarning,
    DataConversionWarning,
    DataDimensionalityWarning,
    EfficiencyWarning,
    SkipTestWarning,
    UndefinedMetricWarning,
    PositiveSpectrumWarning,
    InconsistentVersionWarning,
    EstimatorCheckFailedWarning,
]
runtime_warning: type[RuntimeWarning] = FitFailedWarning

user_warning: type[UserWarning] = FitFailedWarning  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]

# they can be used with the `warnings` module
assert_type(warnings.warn("The model did not converge.", ConvergenceWarning, stacklevel=2), None)
assert_type(warnings.warn(ConvergenceWarning("The model did not converge."), stacklevel=2), None)
assert_type(warnings.simplefilter("ignore", category=UndefinedMetricWarning), None)
assert_type(warnings.filterwarnings("error", category=FitFailedWarning), None)

with warnings.catch_warnings():
    warnings.simplefilter("error", InconsistentVersionWarning)

warnings.simplefilter("ignore", category=NotFittedError)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# UnsetMetadataPassedError

unset = UnsetMetadataPassedError(
    message="sample_weight is passed, but is not requested.",
    unrequested_params={"sample_weight": [1.0, 2.0]},
    routed_params=Bunch(fit=Bunch()),
)
assert_type(unset, UnsetMetadataPassedError)
assert_type(unset.unrequested_params, dict[str, Any])
assert_type(unset.routed_params, dict[str, Any])
assert_type(unset.args, tuple[Any, ...])
assert_type(UnsetMetadataPassedError(message="", unrequested_params={}, routed_params={}), UnsetMetadataPassedError)

# what scikit-learn does to adapt the message
assert_type(
    UnsetMetadataPassedError(
        message=str(unset).replace("cross_validate.fit", "cross_validate"),
        unrequested_params=unset.unrequested_params,
        routed_params=unset.routed_params,
    ),
    UnsetMetadataPassedError,
)

unset_value_error: ValueError = unset

UnsetMetadataPassedError("sample_weight is not requested", {}, {})  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
UnsetMetadataPassedError(message="sample_weight is not requested")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
UnsetMetadataPassedError(message="", unrequested_params=["sample_weight"], routed_params={})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
UnsetMetadataPassedError(message=None, unrequested_params={}, routed_params={})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# InconsistentVersionWarning

inconsistent = InconsistentVersionWarning(
    estimator_name="LogisticRegression", current_sklearn_version=sklearn.__version__, original_sklearn_version="1.9.2"
)
assert_type(inconsistent, InconsistentVersionWarning)
assert_type(inconsistent.estimator_name, str)
assert_type(inconsistent.current_sklearn_version, str)
assert_type(inconsistent.original_sklearn_version, str)
assert_type(str(inconsistent), str)
assert_type(warnings.warn(inconsistent, stacklevel=2), None)

InconsistentVersionWarning("LogisticRegression", "1.10.0", "1.9.2")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
InconsistentVersionWarning(estimator_name="LogisticRegression", current_sklearn_version="1.10.0")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
InconsistentVersionWarning(estimator_name="PCA", current_sklearn_version=(1, 10, 0), original_sklearn_version="1.9.2")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
InconsistentVersionWarning(estimator_name=estimator, current_sklearn_version="1.10.0", original_sklearn_version="1.9.2")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# EstimatorCheckFailedWarning

failed = EstimatorCheckFailedWarning(
    estimator=estimator,
    check_name="check_estimators_dtypes",
    exception=ValueError("The dtype of the input is not supported."),
    status="failed",
    expected_to_fail=False,
    expected_to_fail_reason="Check is not expected to fail",
)
assert_type(failed, EstimatorCheckFailedWarning)
assert_type(failed.estimator, Any)
assert_type(failed.check_name, str)
assert_type(failed.exception, Exception)
assert_type(failed.status, str)
assert_type(failed.expected_to_fail, bool)
assert_type(failed.expected_to_fail_reason, str)
assert_type(repr(failed), str)

# any object can be the estimator
assert_type(
    EstimatorCheckFailedWarning(
        estimator=object(),
        check_name="check_fit2d_1sample",
        exception=not_fitted,
        status="xfail",
        expected_to_fail=True,
        expected_to_fail_reason="A single sample is not supported.",
    ),
    EstimatorCheckFailedWarning,
)

EstimatorCheckFailedWarning(estimator, "check_estimators_dtypes", ValueError(), "failed", False, "")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
EstimatorCheckFailedWarning(estimator=estimator, check_name="check_estimators_dtypes", exception=ValueError(), status="failed")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
EstimatorCheckFailedWarning(
    estimator=estimator,
    check_name="check_estimators_dtypes",
    exception="The dtype of the input is not supported.",  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
    status="failed",
    expected_to_fail=False,
    expected_to_fail_reason="",
)
EstimatorCheckFailedWarning(
    estimator=estimator,
    check_name="check_estimators_dtypes",
    exception=ValueError(),
    status="failed",
    expected_to_fail="no",  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
    expected_to_fail_reason="",
)
