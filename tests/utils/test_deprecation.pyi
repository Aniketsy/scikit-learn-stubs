from typing import assert_type

from sklearn.utils import deprecated
from sklearn.utils.deprecation import _is_deprecated

def _function(x: int, /, name: str = "") -> float: ...

class _Class:
    def __init__(self, /, size: int) -> None: ...

    size: int

prop: property

###
# The decorator keeps the type of what it decorates.

assert_type(deprecated()(_function)(1, name="spam"), float)
assert_type(deprecated("Use `_other_function` instead.")(_function)(1), float)
assert_type(deprecated(extra="`_Class` is deprecated.")(_Class), type[_Class])
assert_type(deprecated()(_Class)(size=1).size, int)
assert_type(deprecated()(prop), property)
assert_type(deprecated("spam").extra, str)

deprecated()(_function)("spam")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
deprecated()(_Class)("spam")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
deprecated(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
deprecated()("spam")  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
deprecated()()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
# the parentheses are needed
deprecated(_function)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the methods that do it

assert_type(deprecated()._decorate_fun(_function)(1, name="spam"), float)
assert_type(deprecated()._decorate_class(_Class), type[_Class])
assert_type(deprecated()._decorate_property(prop), property)

deprecated()._decorate_fun()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
deprecated()._decorate_fun("spam")  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
deprecated()._decorate_class()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
deprecated()._decorate_class(_function)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
deprecated()._decorate_property()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
deprecated()._decorate_property(_function)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_is_deprecated(_function), bool)
assert_type(_is_deprecated(func=_Class.__init__), bool)

_is_deprecated()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
