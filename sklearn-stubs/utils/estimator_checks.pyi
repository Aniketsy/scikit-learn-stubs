from _typeshed import Incomplete
from typing import Any, Literal, Protocol, TypedDict, type_check_only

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

# Marks this stub as incomplete, so that the names that aren't stubbed yet (e.g. `parametrize_with_checks`) resolve to `Any`.
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
