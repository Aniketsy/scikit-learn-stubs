import re
import warnings
from collections.abc import Callable, Generator, Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, assert_type

import numpy as np
from joblib._parallel_backends import ThreadingBackend  # type: ignore[import-untyped]  # pyright: ignore[reportMissingTypeStubs]
from threadpoolctl import ThreadpoolController  # type: ignore[import-untyped]  # pyright: ignore[reportMissingTypeStubs]

import sklearn
from sklearn._config import _Config
from sklearn.metrics import accuracy_score
from sklearn.utils.parallel import (
    Parallel,
    _FuncWrapper,
    _Task,
    _ThreadpoolController,
    _WarningFilter,
    _get_threadpool_controller,
    _threadpool_controller,
    _threadpool_controller_decorator,
    _with_config_and_warning_filters,
    delayed,
)

def _square(x: float, power: int = 2) -> float: ...
def _count(*names: str, **counts: int) -> int: ...
def _no_result(x: float) -> None: ...

class _Model:
    def __init__(self, alpha: float = 1.0) -> None: ...
    def fit(self, X: list[float], y: list[int] | None = None) -> _Model: ...
    @staticmethod
    def load(path: str) -> _Model: ...
    def __call__(self, x: float) -> str: ...

# a progress bar, like in many projects
class _WithProgress(Parallel):
    def __init__(self, total: int, n_jobs: int | None = None) -> None: ...

flag: bool
floats: list[float]
names: tuple[str, ...]
counts: dict[str, int]
options: dict[str, Any]
model: _Model
models: list[_Model]
parallel: Parallel
with_progress: _WithProgress
streaming: Parallel[Literal["generator"]]
streaming_unordered: Parallel[Literal["generator_unordered"]]
tasks: list[_Task[float]]
tasks_iterator: Iterator[_Task[float]]
config: _Config
filters: Sequence[_WarningFilter]

###
# the results of the tasks

assert_type(Parallel(n_jobs=2)(delayed(_square)(x) for x in floats), list[float])
assert_type(Parallel()([delayed(_square)(x, power=3) for x in floats]), list[float])
assert_type(Parallel()(delayed(_count)(name) for name in names), list[int])
assert_type(Parallel()(delayed(_no_result)(x) for x in floats), list[None])
assert_type(parallel(iterable=tasks), list[float])
assert_type(parallel(tasks_iterator), list[float])
assert_type(parallel(map(delayed(_square), floats)), list[float])
assert_type(parallel(delayed(_square)(x) if flag else delayed(_square)(x, 3) for x in floats), list[float])
assert_type(with_progress(delayed(_square)(x) for x in floats), list[float])
parallel([])

# a task is the function, its positional arguments, and its keyword arguments
assert_type(parallel([(_square, (1.0, 2), {}), (_square, (1.0,), {"power": 3})]), list[float])
assert_type(parallel((_count, names, counts) for _ in range(3)), list[int])

# something else than a task
parallel(_square(x) for x in floats)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
parallel(delayed(_square) for x in floats)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
parallel(delayed(_square)(1.0))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
parallel(delayed(_square))  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
parallel(floats)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
parallel(delayed(_square)(x) if flag else None for x in floats)  # type: ignore[misc]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
parallel(None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
parallel(tasks, n_jobs=2)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
parallel(tasks, floats)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
parallel()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
parallel([(_square, [1.0], {})])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
parallel([(_square, (1.0,))])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
parallel([(_square, (1.0,), {}, None)])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
parallel([("square", (1.0,), {})])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
parallel([(_square, (1.0,), {1: 2})])  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
parallel([(_square, (1.0,), [("power", 3)])])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# as a generator

assert_type(Parallel(), Parallel[Literal["list"]])
assert_type(Parallel(return_as="list"), Parallel[Literal["list"]])
assert_type(Parallel(return_as="generator"), Parallel[Literal["generator"]])
assert_type(Parallel(return_as="generator_unordered"), Parallel[Literal["generator_unordered"]])
assert_type(Parallel(2, "threading", "generator"), Parallel[Literal["generator"]])
assert_type(Parallel(**options)(tasks), list[float])

# NOTE: mypy sees a list, because the base class of `Parallel` has no types.
assert_type(streaming(delayed(_square)(x) for x in floats), Generator[float])  # type: ignore[assert-type]
assert_type(streaming(iterable=tasks), Generator[float])  # type: ignore[assert-type]
assert_type(streaming_unordered(tasks), Generator[float])  # type: ignore[assert-type]
assert_type(Parallel(return_as="generator")(tasks), Generator[float])  # type: ignore[assert-type]
assert_type(Parallel(return_as="generator_unordered")(tasks), Generator[float])  # type: ignore[assert-type]
for result in streaming(tasks):
    assert_type(result, float)
streaming(floats)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
streaming(delayed(_square))  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
streaming(delayed(_square)(x) if flag else None for x in floats)  # type: ignore[misc]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
streaming([(_square, [1.0], {})])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]
streaming(None)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[no-matching-overload]

# as a context manager
with Parallel(n_jobs=2) as workers:
    assert_type(workers, Parallel[Literal["list"]])
    assert_type(workers(tasks), list[float])
with Parallel(return_as="generator") as streaming_workers:
    assert_type(streaming_workers, Parallel[Literal["generator"]])
with with_progress as progress_workers:
    assert_type(progress_workers, _WithProgress)

###
# the options

Parallel(None, None, "list", 0, None, "all", "auto", None, None, None, None, None)
Parallel(2, "threading", "list", 10, 0.5, "3 * n_jobs", 1, "folder", "10K", "r", "threads", "sharedmem")
Parallel(n_jobs=-1, verbose=True, timeout=1, pre_dispatch=4, temp_folder=Path("folder"), max_nbytes=1_000)
Parallel(
    n_jobs=2.5,
    verbose=np.int64(1),
    timeout=np.float32(0.5),
    pre_dispatch=np.int64(4),
    batch_size=np.int64(1),
    max_nbytes=np.int64(1),
)
Parallel(n_jobs=np.int64(2), mmap_mode="r+", prefer="processes")
Parallel(n_jobs=np.float64(2.5), mmap_mode="w+")
Parallel(mmap_mode="c")
Parallel(backend=ThreadingBackend(n_jobs=2))
Parallel(backend="dask")
# NOTE: mypy accepts every `backend`, because the classes of joblib have no types.
Parallel(backend=2)  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# options of the backend
Parallel(backend="loky", inner_max_num_threads=1, idle_worker_timeout=10.0, initializer=print, initargs=("ready",))
# what is not in the stub comes from joblib
parallel.n_jobs
parallel.print_progress()
# ... but not its `__new__`, which returns another class if the package `joblib-stubs` is installed
assert_type(_WithProgress.__new__(_WithProgress, 3), _WithProgress)
Parallel(n_jobs="2")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(n_jobs=[2])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(return_as="tuple")  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
Parallel(return_as=None)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
Parallel(verbose=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(verbose=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(verbose="yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(timeout="1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(pre_dispatch=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(pre_dispatch=2.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(batch_size="all")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(batch_size=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(batch_size=2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(temp_folder=3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(max_nbytes=1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(max_nbytes=[1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(mmap_mode="rw")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(prefer="thread")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(prefer=True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(require="shared")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(require=True)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
Parallel(None, None, "list", 0, None, "all", "auto", None, None, None, None, None, None)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
# the generator belongs to the second pair of brackets
Parallel(delayed(_square)(x) for x in floats)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# delayed

assert_type(delayed(_square)(1.0), _Task[float])
assert_type(delayed(_square)(1.0, 3), tuple[Callable[..., float], tuple[Any, ...], dict[str, Any]])
assert_type(delayed(function=_square)(x=1.0, power=3), _Task[float])
assert_type(delayed(_count)("a", "b", c=1, d=2), _Task[int])
assert_type(delayed(_count)(*names, **counts), _Task[int])
assert_type(delayed(_no_result)(1.0), _Task[None])

# methods, classes, objects, and functions of other libraries
assert_type(delayed(model.fit)(floats, y=[1]), _Task[_Model])
assert_type(delayed(_Model.fit)(model, floats), _Task[_Model])
assert_type(delayed(_Model.load)("path"), _Task[_Model])
assert_type(delayed(_Model)(alpha=0.5), _Task[_Model])
assert_type(delayed(model)(1.0), _Task[str])
assert_type(delayed(len)(floats), _Task[int])
assert_type(delayed(accuracy_score)([0, 1], [0, 1], normalize=False), _Task[float])
assert_type([delayed(m.fit)(floats) for m in models], list[_Task[_Model]])
assert_type(delayed(lambda: 1)(), _Task[int])

@delayed
def _decorated(x: float, scale: float = 1.0) -> str: ...

assert_type(_decorated(1.0, scale=2.0), _Task[str])

# the arguments are checked like those of the function
delayed(_square)()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
delayed(_square)("1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
delayed(_square)(1.0, 2, 3)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
delayed(_square)(1.0, pwr=3)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
delayed(_square)(1.0, power="3")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
delayed(_count)(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
delayed(_count)("a", b="c")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
delayed(model.fit)("X")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
delayed(_Model)(beta=1.0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
_decorated("1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the arguments belong into the second pair of brackets
delayed(_square, 1.0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
delayed(_square(1.0))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
delayed("square")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
delayed(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
delayed()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

###
# private

wrapper = _FuncWrapper(_square)
assert_type(_FuncWrapper(function=_square)(1.0, power=3), float)
assert_type(wrapper(1.0), float)
assert_type(wrapper.function(1.0, 3), float)
assert_type(wrapper.with_config_and_warning_filters(config, filters)(1.0, 3), float)
assert_type(wrapper.config, _Config)
assert_type(wrapper.warning_filters, Sequence[_WarningFilter])
assert_type(
    filters[0],
    tuple[str, str | re.Pattern[str] | None, type[Warning] | tuple[type[Warning], ...], str | re.Pattern[str] | None, int],
)
wrapper.with_config_and_warning_filters(config=sklearn.get_config(), warning_filters=warnings.filters)
_FuncWrapper(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_FuncWrapper()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
wrapper("1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
wrapper.function("1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
wrapper.with_config_and_warning_filters(config, filters)("1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
wrapper.with_config_and_warning_filters(config)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
wrapper.with_config_and_warning_filters({"assume": True}, filters)  # type: ignore[typeddict-item, typeddict-unknown-key]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-typed-dict-key]
wrapper.with_config_and_warning_filters(config, ["error"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

assert_type(_with_config_and_warning_filters(wrapper, config, warnings.filters)(1.0), float)
assert_type(_with_config_and_warning_filters(delayed_func=_square, config=config, warning_filters=filters)(1.0, 3), float)
_with_config_and_warning_filters(1, config, filters)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
_with_config_and_warning_filters(_square, {"assume": True}, filters)  # type: ignore[typeddict-item, typeddict-unknown-key]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-typed-dict-key]
_with_config_and_warning_filters(_square, config, ["error"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_with_config_and_warning_filters(_square, config)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

@_threadpool_controller_decorator()
def _limited(x: float, power: int = 2) -> float: ...

assert_type(_limited(1.0, power=3), float)
assert_type(_threadpool_controller_decorator(1, "blas")(_square)(1.0), float)
_threadpool_controller_decorator(limits=None, user_api=None)(_square)
_threadpool_controller_decorator(limits="sequential_blas_under_openmp", user_api="openmp")(_square)
_threadpool_controller_decorator(limits={"blas": 1})(_square)
_threadpool_controller_decorator(limits=[{"prefix": "libgomp", "num_threads": 1}])(_square)
_limited("1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_threadpool_controller_decorator(limits="1")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_threadpool_controller_decorator(limits=1.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_threadpool_controller_decorator(user_api="mkl")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_threadpool_controller_decorator()(1)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]

assert_type(_threadpool_controller, ThreadpoolController | None)
assert_type(_get_threadpool_controller(), ThreadpoolController)
assert_type(_ThreadpoolController(), ThreadpoolController)
_get_threadpool_controller(1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
