from collections.abc import Callable, Generator, Iterator, Mapping
from functools import partial
from types import FunctionType
from typing import Any, Literal, assert_type

import numpy as np
import pytest

import sklearn.utils.estimator_checks
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import Tags
from sklearn.utils._tags import _HasTags
from sklearn.utils.estimator_checks import (
    _Check,
    _CheckCallback,
    _CheckResult,
    check_estimator,
    estimator_checks_generator,
    parametrize_with_checks,
)

type _Mark = Literal["xfail", "skip"] | None

class _Regressor(RegressorMixin, BaseEstimator): ...

# an estimator that doesn't inherit from `BaseEstimator`
class _DuckTyped:
    def __sklearn_tags__(self) -> Tags: ...

class _WithoutTags:
    def fit(self, X: object, y: object) -> object: ...

type _Checks = Generator[tuple[_Regressor, _Check]]
type _SkippedChecks = Generator[tuple[_Regressor, Callable[[_HasTags], None]]]
type _MarkedChecks = Generator[tuple[_Regressor, _Check] | pytest.ParameterSet]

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
def _get_reasons_of_regressor(estimator: _Regressor) -> dict[str, str]: ...
def _get_some_reasons(estimator: object) -> dict[str, str] | None: ...
def _get_reasons_mapping(estimator: object) -> Mapping[str, str]: ...
def _get_names(estimator: object) -> list[str]: ...

regressor: _Regressor
regressors: list[_Regressor]
regressors_by_name: dict[str, _Regressor]
regressors_iterator: Iterator[_Regressor]
flag: bool
mark: _Mark
check: _Check
reasons: dict[str, str]
reasons_mapping: Mapping[str, str]
result: _CheckResult
callback: _CheckCallback

###
# estimator_checks_generator

assert_type(estimator_checks_generator(regressor), _Checks)
assert_type(estimator_checks_generator(estimator=_DuckTyped()), Generator[tuple[_DuckTyped, _Check]])
assert_type(
    estimator_checks_generator(regressor, legacy=np.True_, expected_failed_checks=None, mark=None, xfail_strict=None), _Checks
)
assert_type(
    estimator_checks_generator(regressor, legacy=flag, expected_failed_checks=reasons_mapping, xfail_strict=np.False_), _Checks
)
assert_type(estimator_checks_generator(regressor, xfail_strict=flag), _Checks)
estimator_checks_generator(regressor, mark=mark)

# a check that is skipped is a function
assert_type(estimator_checks_generator(regressor, mark="skip"), _SkippedChecks)
assert_type(
    estimator_checks_generator(estimator=_DuckTyped(), mark="skip"), Generator[tuple[_DuckTyped, Callable[[_HasTags], None]]]
)
assert_type(
    estimator_checks_generator(regressor, legacy=np.True_, expected_failed_checks=None, mark="skip", xfail_strict=None),
    _SkippedChecks,
)
assert_type(
    estimator_checks_generator(
        regressor, legacy=flag, expected_failed_checks=reasons_mapping, mark="skip", xfail_strict=np.False_
    ),
    _SkippedChecks,
)
assert_type(estimator_checks_generator(regressor, mark="skip", xfail_strict=flag), _SkippedChecks)

# a check that is marked is a `pytest.param(...)`
assert_type(estimator_checks_generator(regressor, mark="xfail"), _MarkedChecks)
assert_type(
    estimator_checks_generator(estimator=_DuckTyped(), mark="xfail"), Generator[tuple[_DuckTyped, _Check] | pytest.ParameterSet]
)
assert_type(
    estimator_checks_generator(regressor, legacy=np.True_, expected_failed_checks=None, mark="xfail", xfail_strict=None),
    _MarkedChecks,
)
assert_type(
    estimator_checks_generator(
        regressor, legacy=flag, expected_failed_checks=reasons_mapping, mark="xfail", xfail_strict=np.False_
    ),
    _MarkedChecks,
)
assert_type(estimator_checks_generator(regressor, mark="xfail", xfail_strict=flag), _MarkedChecks)
assert_type(
    pytest.mark.parametrize(("estimator", "check"), estimator_checks_generator(regressor, mark="xfail")), pytest.MarkDecorator
)

# it needs an object, and not a class
estimator_checks_generator(_Regressor)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
estimator_checks_generator(_Regressor, mark="skip")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(_Regressor, mark="xfail")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(_WithoutTags())  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
estimator_checks_generator([regressor])  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
estimator_checks_generator([regressor], mark="skip")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator([regressor], mark="xfail")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
estimator_checks_generator(None, mark="skip")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(None, mark="xfail")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(mark="skip")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-type, missing-argument]
estimator_checks_generator(mark="xfail")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-type, missing-argument]
estimator_checks_generator(regressor, False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, on_fail=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, mark="skip", on_fail=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, mark="xfail", on_fail=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]

# all other values for `mark` would do the same as "skip"
estimator_checks_generator(regressor, mark="fail")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, mark=False)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

# it needs a dictionary, and not a function
estimator_checks_generator(regressor, expected_failed_checks=_get_reasons)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, expected_failed_checks=_get_reasons, mark="skip")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, expected_failed_checks=_get_reasons, mark="xfail")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, expected_failed_checks=["check_x"])  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, expected_failed_checks=["check_x"], mark="skip")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, expected_failed_checks=["check_x"], mark="xfail")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, expected_failed_checks={"check_x": None})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, expected_failed_checks={"check_x": None}, mark="skip")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, expected_failed_checks={"check_x": None}, mark="xfail")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, expected_failed_checks={1: "the reason"})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, expected_failed_checks={1: "the reason"}, mark="skip")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, expected_failed_checks={1: "the reason"}, mark="xfail")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

estimator_checks_generator(regressor, legacy=1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, legacy=1, mark="skip")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, legacy=1, mark="xfail")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, legacy=None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, legacy=None, mark="skip")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, legacy=None, mark="xfail")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, xfail_strict=1)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, xfail_strict=1, mark="skip")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
estimator_checks_generator(regressor, xfail_strict=1, mark="xfail")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# a check of the generator

as_partial: partial[None] = check
assert_type(check(regressor), None)
assert_type(check(_DuckTyped()), None)
assert_type(check.keywords, dict[str, Any])
assert_type(check.func.__name__, str)
assert_type(check.func, FunctionType)  # type: ignore[assert-type]  # a `MethodType` in mypy
assert_type([c.func.__name__ for _, c in estimator_checks_generator(regressor)], list[str])

# it already has the name of the estimator
check()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
check(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check(_Regressor)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
check("_Regressor", regressor)  # type: ignore[arg-type, call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count, bad-argument-type]
check(estimator=regressor)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
check.__name__  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]

# a function has no `func`, and a `pytest.param(...)` has three values
[c.func for _, c in estimator_checks_generator(regressor, expected_failed_checks=reasons, mark="skip")]  # type: ignore[attr-defined]  # pyright: ignore[reportFunctionMemberAccess]  # pyrefly: ignore[missing-attribute]
[c for _, c in estimator_checks_generator(regressor, expected_failed_checks=reasons, mark="xfail")]  # type: ignore[misc]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-unpacking]

###
# parametrize_with_checks

assert_type(parametrize_with_checks([regressor]), pytest.MarkDecorator)
assert_type(parametrize_with_checks(estimators=[regressor, _DuckTyped()]), pytest.MarkDecorator)
assert_type(parametrize_with_checks((regressor,)), pytest.MarkDecorator)
assert_type(parametrize_with_checks(regressors), pytest.MarkDecorator)
assert_type(parametrize_with_checks(regressors_by_name.values()), pytest.MarkDecorator)
assert_type(parametrize_with_checks([regressor], legacy=False, xfail_strict=True), pytest.MarkDecorator)
assert_type(parametrize_with_checks([regressor], legacy=np.True_, xfail_strict=np.False_), pytest.MarkDecorator)
assert_type(parametrize_with_checks([regressor], legacy=flag, xfail_strict=flag), pytest.MarkDecorator)
assert_type(parametrize_with_checks([regressor], expected_failed_checks=None, xfail_strict=None), pytest.MarkDecorator)
assert_type(parametrize_with_checks([regressor], expected_failed_checks=_get_reasons), pytest.MarkDecorator)
assert_type(parametrize_with_checks([regressor], expected_failed_checks=_get_reasons_of_regressor), pytest.MarkDecorator)
assert_type(parametrize_with_checks([regressor], expected_failed_checks=_get_some_reasons), pytest.MarkDecorator)
assert_type(parametrize_with_checks([regressor], expected_failed_checks=_get_reasons_mapping), pytest.MarkDecorator)
assert_type(
    parametrize_with_checks([regressor], expected_failed_checks=lambda estimator: {"check_x": f"{estimator}"}),
    pytest.MarkDecorator,
)

# the decorated function keeps its type
@parametrize_with_checks([regressor])
def _test(estimator: _Regressor, check: Callable[[_Regressor], object]) -> bool: ...

assert_type(_test(regressor, _get_reasons), bool)
_test("ridge", _get_reasons)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# it needs a list of objects, and not of classes
parametrize_with_checks([_Regressor])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([regressor, _Regressor])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([_WithoutTags()])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks(["ridge"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([("ridge", regressor)])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([None])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks(regressor)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks(_Regressor)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks(regressors_by_name)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

# these are empty when they are read for the second time, so there would be no checks
parametrize_with_checks(regressors_iterator)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks(_Regressor() for _ in range(3))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

parametrize_with_checks([regressor], False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
parametrize_with_checks([regressor], legacy="no")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([regressor], legacy=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([regressor], legacy=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([regressor], xfail_strict="no")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([regressor], xfail_strict=1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([regressor], on_fail="warn")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]

# it needs a function, and would ignore a dictionary
parametrize_with_checks([regressor], expected_failed_checks={"check_x": "the reason"})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([regressor], expected_failed_checks=reasons)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([regressor], expected_failed_checks=_get_reasons(regressor))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([regressor], expected_failed_checks=["check_x"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([regressor], expected_failed_checks=_get_names)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([regressor], expected_failed_checks=lambda _: "the reason")  # type: ignore[arg-type, return-value]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([regressor], expected_failed_checks=lambda _: {"check_x": None})  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]
parametrize_with_checks([regressor], expected_failed_checks=lambda: {"check_x": "the reason"})  # type: ignore[arg-type, misc]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
parametrize_with_checks([regressor], expected_failed_checks=lambda _, name: {name: "the reason"})  # type: ignore[arg-type, misc]  # pyright: ignore[reportArgumentType, reportUnknownLambdaType]  # pyrefly: ignore[bad-argument-type, implicit-any-lambda]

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
