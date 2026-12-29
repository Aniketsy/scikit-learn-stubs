from _typeshed import Incomplete
from collections.abc import Callable, Collection, Generator, Mapping
from functools import partial
from types import FunctionType
from typing import Any, Literal, Protocol, TypedDict, overload, override, type_check_only

import pytest

from sklearn._typing import Bool
from sklearn.utils._tags import _HasTags

# NOTE: pytest is not a dependency of the stubs, because only two of the functions need it. Without it, its types are `Any`.

type _CheckStatus = Literal["xfail", "failed", "skipped", "passed"]

# What `check_estimator` returns for each check. The `exception` is `None` if the check has passed.
@type_check_only
class _CheckResult(TypedDict):
    estimator: Any
    check_name: str
    exception: Exception | None
    status: _CheckStatus
    expected_to_fail: bool
    expected_to_fail_reason: str

# NOTE: A callback is called with keywords, so its parameters need these names. The documentation annotates its `exception` as an
# `Exception`, although that is `None` if the check has passed. `Exception | Any` accepts both.
@type_check_only
class _CheckCallback(Protocol):
    def __call__(
        self,
        /,
        *,
        estimator: Any,
        check_name: str,
        exception: Exception | Any,
        status: _CheckStatus,
        expected_to_fail: bool,
        expected_to_fail_reason: str,
    ) -> object: ...

# What `estimator_checks_generator` yields as a check. At runtime this is a `functools.partial` that already has the name of the
# estimator. Its `func` is always a function, so there is a `__name__`.
@type_check_only
class _Check(partial[None]):
    @property
    @override
    def func(self, /) -> FunctionType: ...
    @override
    def __call__(self, estimator: _HasTags, /) -> None: ...

# NOTE: The checks that are expected to fail are different if they are marked. With "skip", such a check is a function that has no
# `func`. With "xfail", there is a `pytest.param(...)` in place of the tuple, so `for estimator, check in ...` raises an error.
@overload
def estimator_checks_generator[EstimatorT: _HasTags](
    estimator: EstimatorT,
    *,
    legacy: Bool = True,
    expected_failed_checks: Mapping[str, str] | None = None,
    mark: None = None,
    xfail_strict: Bool | None = None,
) -> Generator[tuple[EstimatorT, _Check]]: ...
@overload
def estimator_checks_generator[EstimatorT: _HasTags](
    estimator: EstimatorT,
    *,
    legacy: Bool = True,
    expected_failed_checks: Mapping[str, str] | None = None,
    mark: Literal["skip"],
    xfail_strict: Bool | None = None,
) -> Generator[tuple[EstimatorT, Callable[[_HasTags], None]]]: ...
@overload
def estimator_checks_generator[EstimatorT: _HasTags](
    estimator: EstimatorT,
    *,
    legacy: Bool = True,
    expected_failed_checks: Mapping[str, str] | None = None,
    mark: Literal["xfail"],
    xfail_strict: Bool | None = None,
) -> Generator[tuple[EstimatorT, _Check] | pytest.ParameterSet]: ...

# NOTE: The `estimators` are read twice. A generator would be empty the second time, and pytest would run no checks. That is why
# this is a `Collection`, and not an `Iterable`.
# NOTE: `expected_failed_checks` is a function here. The dictionary that `check_estimator` takes would be ignored.
def parametrize_with_checks(
    estimators: Collection[_HasTags],
    *,
    legacy: Bool = True,
    expected_failed_checks: Callable[[Any], Mapping[str, str] | None] | None = None,
    xfail_strict: Bool | None = None,
) -> pytest.MarkDecorator: ...

# NOTE: The checks read the tags of the estimator, so this is not an `Estimator`. A class that is passed in place of an object is
# reported this way. `None` is only accepted because it is the default at runtime: it raises an error.
# NOTE: A `callback` needs an `on_fail` that is not "raise", and raises an error otherwise. This is not described here.
def check_estimator(
    estimator: _HasTags | None = None,
    *,
    legacy: Bool = True,
    expected_failed_checks: dict[str, str] | None = None,
    on_skip: Literal["warn"] | None = "warn",
    on_fail: Literal["raise", "warn"] | None = "raise",
    callback: _CheckCallback | None = None,
) -> list[_CheckResult]: ...

# Marks this stub as incomplete, so that the names that aren't stubbed yet (e.g. `check_fit1d`) resolve to `Any`.
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
