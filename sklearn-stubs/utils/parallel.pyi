import os
import re
from collections.abc import Callable, Generator, Iterable, Sequence
from typing import Any, Generic, Literal, Self, overload, override
from typing_extensions import TypeVar

import joblib  # type: ignore[import-untyped]  # pyright: ignore[reportMissingTypeStubs]
import threadpoolctl  # type: ignore[import-untyped]  # pyright: ignore[reportMissingTypeStubs]
from joblib._parallel_backends import ParallelBackendBase  # type: ignore[import-untyped]  # pyright: ignore[reportMissingTypeStubs]

from sklearn._config import _Config
from sklearn._typing import Float, Int

# the function, the positional arguments, and the keyword arguments
type _Task[ResultT] = tuple[Callable[..., ResultT], tuple[Any, ...], dict[str, Any]]
# an item of `warnings.filters`: the action, the message, the category, the module, and the line number
type _WarningFilter = tuple[
    str, str | re.Pattern[str] | None, type[Warning] | tuple[type[Warning], ...], str | re.Pattern[str] | None, int
]

# NOTE: The new syntax for type variables has no defaults before Python 3.13. These are constraints and not a bound,
# because zuban infers a `str` for the latter.
_ReturnAsT = TypeVar("_ReturnAsT", Literal["list"], Literal["generator"], Literal["generator_unordered"], default=Literal["list"])

###

_ThreadpoolController = threadpoolctl.ThreadpoolController
_threadpool_controller: threadpoolctl.ThreadpoolController | None

def _with_config_and_warning_filters[FuncT: Callable[..., object]](
    delayed_func: FuncT, config: _Config, warning_filters: Sequence[_WarningFilter]
) -> FuncT: ...

# NOTE: The constructor and `__enter__` are those of `joblib.Parallel`. They are repeated here, because joblib has no types.
class Parallel(joblib.Parallel, Generic[_ReturnAsT]):  # type: ignore[misc]
    # NOTE: The separate package `joblib-stubs` has a `__new__` that returns the class of joblib. This one hides it.
    def __new__(cls, *args: Any, **kwargs: Any) -> Self: ...
    def __init__(
        self,
        n_jobs: Float | None = ...,
        backend: str | ParallelBackendBase | None = ...,
        return_as: _ReturnAsT = ...,
        verbose: Int = ...,
        timeout: Float | None = None,
        pre_dispatch: Int | str = "2 * n_jobs",
        batch_size: Int | Literal["auto"] = "auto",
        temp_folder: str | os.PathLike[str] | None = ...,
        max_nbytes: Int | str | None = ...,
        mmap_mode: Literal["r+", "r", "w+", "c"] | None = ...,
        prefer: Literal["processes", "threads"] | None = ...,
        require: Literal["sharedmem"] | None = ...,
        **backend_kwargs: Any,
    ) -> None: ...
    @override
    def __enter__(self) -> Self: ...
    # NOTE: mypy always takes the first overload, because a class with an untyped base class matches every `self`.
    @overload
    @override
    def __call__[ResultT](self: Parallel[Literal["list"]], iterable: Iterable[_Task[ResultT]]) -> list[ResultT]: ...
    @overload
    def __call__[ResultT](  # ty: ignore[incompatible-method-override]
        self: Parallel[Literal["generator"]] | Parallel[Literal["generator_unordered"]], iterable: Iterable[_Task[ResultT]]
    ) -> Generator[ResultT]: ...

def delayed[**Tss, ResultT](function: Callable[Tss, ResultT]) -> Callable[Tss, _Task[ResultT]]: ...

class _FuncWrapper[**Tss, ResultT]:
    function: Callable[Tss, ResultT]
    # these two are only set by `with_config_and_warning_filters`
    config: _Config
    warning_filters: Sequence[_WarningFilter]

    def __init__(self, function: Callable[Tss, ResultT]) -> None: ...
    def with_config_and_warning_filters(self, config: _Config, warning_filters: Sequence[_WarningFilter]) -> Self: ...
    def __call__(self, *args: Tss.args, **kwargs: Tss.kwargs) -> ResultT: ...

def _get_threadpool_controller() -> threadpoolctl.ThreadpoolController: ...
def _threadpool_controller_decorator[FuncT: Callable[..., object]](
    limits: int | dict[str, Any] | list[Any] | Literal["sequential_blas_under_openmp"] | None = 1,
    user_api: Literal["blas", "openmp"] | None = "blas",
) -> Callable[[FuncT], FuncT]: ...
