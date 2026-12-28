from collections.abc import Callable
from types import MethodType
from typing import Any, overload

# NOTE: The `check` is called with the instance, and returns a true value if the method is available. If it is not, the `check`
# returns a false value or raises an exception.
class _AvailableIfDescriptor[FuncT: Callable[..., object]]:
    fn: FuncT
    check: Callable[[Any], object]
    attribute_name: str

    def __init__(self, /, fn: FuncT, check: Callable[[Any], object], attribute_name: str) -> None: ...
    def _check(self, /, obj: object, owner: type) -> None: ...
    @overload  # on the class
    def __get__(self, /, obj: None, owner: type | None = None) -> FuncT: ...
    @overload  # on an instance
    def __get__(self, /, obj: object, owner: type) -> MethodType: ...

# NOTE: At runtime, the decorated method becomes an `_AvailableIfDescriptor`, and an instance only has the method if the `check`
# returns a true value. A type-checker cannot know that, so the method keeps its type here, as if it were always available.
def available_if[FuncT: Callable[..., object]](check: Callable[[Any], object]) -> Callable[[FuncT], FuncT]: ...
