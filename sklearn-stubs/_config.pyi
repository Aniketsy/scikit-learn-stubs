import threading
from contextlib import _GeneratorContextManager
from typing import Final, Literal, type_check_only
from typing_extensions import TypedDict

type _Display = Literal["text", "diagram"]
type _TransformOutput = Literal["default", "pandas", "polars"]
type _SparseInterface = Literal["sparray", "spmatrix"]

@type_check_only
class _Config(TypedDict, closed=True):
    assume_finite: bool
    working_memory: int
    print_changed_only: bool
    display: _Display
    pairwise_dist_chunk_size: int
    enable_cython_pairwise_dist: bool
    array_api_dispatch: bool
    transform_output: _TransformOutput
    enable_metadata_routing: bool
    enable_metadata_auto_requests: bool
    skip_parameter_validation: bool
    sparse_interface: _SparseInterface

###

_global_config: Final[_Config] = ...
_threadlocal: Final[threading.local] = ...

def _get_threadlocal_config() -> _Config: ...

#
def get_config() -> _Config: ...
def set_config(
    assume_finite: bool | None = None,
    working_memory: int | None = None,
    print_changed_only: bool | None = None,
    display: _Display | None = None,
    pairwise_dist_chunk_size: int | None = None,
    enable_cython_pairwise_dist: bool | None = None,
    array_api_dispatch: bool | None = None,
    transform_output: _TransformOutput | None = None,
    enable_metadata_routing: bool | None = None,
    enable_metadata_auto_requests: bool | None = None,
    skip_parameter_validation: bool | None = None,
    sparse_interface: _SparseInterface | None = None,
) -> None: ...
def config_context(
    *,
    assume_finite: bool | None = None,
    working_memory: int | None = None,
    print_changed_only: bool | None = None,
    display: _Display | None = None,
    pairwise_dist_chunk_size: int | None = None,
    enable_cython_pairwise_dist: bool | None = None,
    array_api_dispatch: bool | None = None,
    transform_output: _TransformOutput | None = None,
    enable_metadata_routing: bool | None = None,
    enable_metadata_auto_requests: bool | None = None,
    skip_parameter_validation: bool | None = None,
    sparse_interface: _SparseInterface | None = None,
) -> _GeneratorContextManager[None]: ...
