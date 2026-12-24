from typing import Any, assert_type

from sklearn.utils import Bunch
from sklearn.utils._bunch import Bunch as _Bunch

bunch = Bunch(a=1, b="two")
assert_type(bunch, Bunch)
assert_type(Bunch(), Bunch)
assert_type(_Bunch(a=1), Bunch)

# the keys are also available as attributes
assert_type(bunch["a"], Any)
assert_type(bunch.a, Any)
assert_type(bunch.get("b"), Any | None)
assert_type(bunch.get("b", "default"), Any)
assert_type(bunch._set_deprecated(3, new_key="c", deprecated_key="d", warning_message="d is deprecated"), None)
bunch["c"] = 3
bunch.d = 4.0

# a bunch is a dict
mapping: dict[str, Any] = bunch
assert_type(len(bunch), int)
assert_type(list(bunch), list[str])
assert_type(list(bunch.values()), list[Any])
for key in bunch:
    assert_type(key, str)

Bunch({"a": 1})  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
bunch[0]  # type: ignore[index]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-index]
bunch._set_deprecated(3, "c", "d", "d is deprecated")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]
