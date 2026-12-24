from typing import Any

__all__ = [
    "ConvergenceWarning",
    "DataConversionWarning",
    "DataDimensionalityWarning",
    "EfficiencyWarning",
    "EstimatorCheckFailedWarning",
    "FitFailedWarning",
    "NotFittedError",
    "PositiveSpectrumWarning",
    "SkipTestWarning",
    "UndefinedMetricWarning",
    "UnsetMetadataPassedError",
]

class UnsetMetadataPassedError(ValueError):
    unrequested_params: dict[str, Any]
    routed_params: dict[str, Any]

    def __init__(self, /, *, message: str, unrequested_params: dict[str, Any], routed_params: dict[str, Any]) -> None: ...

class NotFittedError(ValueError, AttributeError): ...
class ConvergenceWarning(UserWarning): ...
class DataConversionWarning(UserWarning): ...
class DataDimensionalityWarning(UserWarning): ...
class EfficiencyWarning(UserWarning): ...
class FitFailedWarning(RuntimeWarning): ...
class SkipTestWarning(UserWarning): ...
class UndefinedMetricWarning(UserWarning): ...
class PositiveSpectrumWarning(UserWarning): ...

# this one is not in `__all__` at runtime either
class InconsistentVersionWarning(UserWarning):
    estimator_name: str
    current_sklearn_version: str
    original_sklearn_version: str

    def __init__(self, /, *, estimator_name: str, current_sklearn_version: str, original_sklearn_version: str) -> None: ...

class EstimatorCheckFailedWarning(UserWarning):
    estimator: Any
    check_name: str
    exception: Exception
    status: str
    expected_to_fail: bool
    expected_to_fail_reason: str

    def __init__(
        self,
        /,
        *,
        estimator: object,
        check_name: str,
        exception: Exception,
        status: str,
        expected_to_fail: bool,
        expected_to_fail_reason: str,
    ) -> None: ...
