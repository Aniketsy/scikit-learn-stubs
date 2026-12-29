from _typeshed import Incomplete
from collections.abc import Callable, Collection, Mapping
from typing import Any, Literal, Protocol, TypedDict, type_check_only

import pytest

from sklearn._typing import Bool
from sklearn.utils._tags import _HasTags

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

# NOTE: The `estimators` are read twice. A generator would be empty the second time, and pytest would run no checks. That is why
# this is a `Collection`, and not an `Iterable`.
# NOTE: `expected_failed_checks` is a function here. The dictionary that `check_estimator` takes would be ignored.
# NOTE: pytest is only needed for this decorator, so it is not a dependency of the stubs. Without it, the result is `Any`.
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

# Marks this stub as incomplete, so that the names that aren't stubbed yet (e.g. `estimator_checks_generator`) resolve to `Any`.
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
