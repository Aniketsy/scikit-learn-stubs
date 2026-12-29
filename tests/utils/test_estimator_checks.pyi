from collections.abc import Mapping
from typing import Any, Literal, assert_type

import numpy as np

import sklearn.utils.estimator_checks
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import Tags
from sklearn.utils.estimator_checks import _CheckCallback, _CheckResult, check_estimator

class _Regressor(RegressorMixin, BaseEstimator): ...

# an estimator that doesn't inherit from `BaseEstimator`
class _DuckTyped:
    def __sklearn_tags__(self) -> Tags: ...

class _WithoutTags:
    def fit(self, X: object, y: object) -> object: ...

# the callback of the documentation
def _log(
    estimator: _Regressor,
    check_name: str,
    exception: Exception,
    status: Literal["xfail", "failed", "skipped", "passed"],
    expected_to_fail: bool,
    expected_to_fail_reason: str,
) -> None: ...
def _count(
    *,
    status: str,
    check_name: str,
    estimator: object,
    exception: Exception | None,
    expected_to_fail_reason: str,
    expected_to_fail: bool,
) -> int: ...
def _short(check_name: str, **kwargs: object) -> None: ...
def _other_names(
    estimator: object, name: str, exception: Exception, status: str, expected_to_fail: bool, expected_to_fail_reason: str
) -> None: ...
def _other_type(exception: str, **kwargs: object) -> None: ...
def _get_reasons(estimator: object) -> dict[str, str]: ...

regressor: _Regressor
flag: bool
reasons: dict[str, str]
reasons_mapping: Mapping[str, str]
result: _CheckResult
callback: _CheckCallback

###
# check_estimator

assert_type(check_estimator(regressor), list[_CheckResult])
assert_type(check_estimator(estimator=regressor), list[_CheckResult])
assert_type(check_estimator(_DuckTyped()), list[_CheckResult])
assert_type(check_estimator(regressor, legacy=False, on_skip=None, on_fail=None), list[_CheckResult])
assert_type(check_estimator(regressor, legacy=np.True_, on_skip="warn", on_fail="warn"), list[_CheckResult])
assert_type(check_estimator(regressor, legacy=flag, on_fail="raise", callback=None), list[_CheckResult])
assert_type(check_estimator(regressor, expected_failed_checks={"check_x": "the reason"}), list[_CheckResult])
assert_type(check_estimator(regressor, expected_failed_checks=reasons), list[_CheckResult])
assert_type(check_estimator(regressor, expected_failed_checks=None), list[_CheckResult])
assert_type(check_estimator(regressor, on_fail=None, callback=_log), list[_CheckResult])
assert_type(check_estimator(regressor, on_fail="warn", callback=_count), list[_CheckResult])
assert_type(check_estimator(regressor, on_fail=None, callback=_short), list[_CheckResult])
# this raises an error, although `None` is the default value in scikit-learn
assert_type(check_estimator(None), list[_CheckResult])

# it needs an object, and not a class
check_estimator(_Regressor)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(_WithoutTags())  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator("ridge")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator([regressor])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(Estimator=regressor)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
check_estimator(regressor, False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
check_estimator(regressor, generate_only=True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
check_estimator(regressor, legacy=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, legacy=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, on_skip="raise")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, on_skip=False)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, on_fail="ignore")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, on_fail=False)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, expected_failed_checks="check_x")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, expected_failed_checks=["check_x"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, expected_failed_checks={"check_x"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, expected_failed_checks={"check_x": None})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]
check_estimator(regressor, expected_failed_checks={1: "the reason"})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]
check_estimator(regressor, expected_failed_checks=reasons_mapping)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, expected_failed_checks=_get_reasons)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, on_fail=None, callback="print")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, on_fail=None, callback=print)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, on_fail=None, callback=lambda estimator, check_name: None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, on_fail=None, callback=_other_names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check_estimator(regressor, on_fail=None, callback=_other_type)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the result of a check

assert_type(result["estimator"], Any)
assert_type(result["check_name"], str)
assert_type(result["exception"], Exception | None)
assert_type(result["status"], Literal["xfail", "failed", "skipped", "passed"])
assert_type(result["expected_to_fail"], bool)
assert_type(result["expected_to_fail_reason"], str)

result["name"]  # type: ignore[typeddict-item]  # pyright: ignore[reportGeneralTypeIssues]  # pyrefly: ignore[bad-typed-dict-key]
result.status  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

# a callback gets the same, and its `exception` can also be `None`
assert_type(
    callback(
        estimator=regressor,
        check_name="check_x",
        exception=None,
        status="passed",
        expected_to_fail=False,
        expected_to_fail_reason="",
    ),
    object,
)

###
# the names of the module that aren't stubbed yet are `Any`

assert_type(sklearn.utils.estimator_checks.does_not_exist, Any)
