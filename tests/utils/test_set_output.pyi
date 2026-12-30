from types import ModuleType
from typing import Any, assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp

from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils._set_output import (
    ADAPTERS_MANAGER,
    ContainerAdapterProtocol,
    ContainerAdaptersManager,
    PandasAdapter,
    PolarsAdapter,
    _SetOutputMixin,
    _auto_wrap_is_configured,
    _get_adapter_from_container,
    _get_container_adapter,
    _get_output_config,
    _safe_set_output,
    _wrap_data_with_container,
    _wrap_method_output,
    check_library_installed,
)

# `set_output` is only available at runtime if the estimator has a `get_feature_names_out` method
class _Transformer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    def transform(self, X: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...

class _EstimatorWithSetOutput(_SetOutputMixin):
    def transform(self, X: onp.ToFloat2D) -> onp.Array2D[np.float64]: ...
    def get_feature_names_out(self, input_features: npt.ArrayLike | None = None) -> npt.NDArray[np.object_]: ...

class _EstimatorNoSetOutput(_SetOutputMixin, auto_wrap_output_keys=None): ...
class _EstimatorManyKeys(_SetOutputMixin, auto_wrap_output_keys=("transform", "predict")): ...

# an adapter of another dataframe library
class _CustomAdapter:
    container_lib: str

    def create_container(
        self, X_output: object, X_original: object, columns: npt.ArrayLike | None, inplace: bool = False
    ) -> list[object]: ...
    def is_supported_container(self, X: object) -> bool: ...
    def rename_columns(self, X: object, columns: npt.ArrayLike) -> list[object]: ...
    def hstack(self, Xs: list[Any]) -> list[object]: ...

# an adapter that does not accept the `list[str]` that scikit-learn passes as well
class _ArrayOnlyAdapter:
    container_lib: str

    def create_container(
        self, X_output: object, X_original: object, columns: npt.NDArray[np.object_] | None, inplace: bool = False
    ) -> list[object]: ...
    def is_supported_container(self, X: object) -> bool: ...
    def rename_columns(self, X: object, columns: npt.NDArray[np.object_]) -> list[object]: ...
    def hstack(self, Xs: list[Any]) -> list[object]: ...

X: onp.Array2D[np.float64]
columns: onp.Array1D[np.object_]
transformer: _Transformer
estimator: BaseEstimator

###

assert_type(check_library_installed("pandas"), ModuleType)

###
# the container adapters

pandas_adapter: ContainerAdapterProtocol = PandasAdapter()
polars_adapter: ContainerAdapterProtocol = PolarsAdapter()
custom_adapter: ContainerAdapterProtocol = _CustomAdapter()
array_only_adapter: ContainerAdapterProtocol = _ArrayOnlyAdapter()  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]
invalid_adapter: ContainerAdapterProtocol = object()  # type: ignore[assignment]  # pyright: ignore[reportAssignmentType]  # pyrefly: ignore[bad-assignment]

assert_type(PandasAdapter().container_lib, str)
assert_type(PolarsAdapter().container_lib, str)
assert_type(pandas_adapter.create_container(X, X, columns), Any)
assert_type(pandas_adapter.create_container(X, X, columns=None, inplace=True), Any)
assert_type(pandas_adapter.create_container(X, X, ["a", "b"]), Any)
assert_type(pandas_adapter.is_supported_container(X), bool)
assert_type(pandas_adapter.rename_columns(X, columns), Any)
assert_type(pandas_adapter.rename_columns(X, ["a", "b"]), Any)
assert_type(pandas_adapter.hstack([X, X]), Any)
assert_type(PandasAdapter().create_container(X, X, ["a", "b"]), Any)
assert_type(PandasAdapter().rename_columns(X, ["a", "b"]), Any)
assert_type(PolarsAdapter().create_container(X, X, columns, inplace=False), Any)
assert_type(PolarsAdapter().hstack((X, X)), Any)

assert_type(ADAPTERS_MANAGER, ContainerAdaptersManager)
assert_type(ADAPTERS_MANAGER.adapters, dict[str, ContainerAdapterProtocol])
assert_type(ADAPTERS_MANAGER.supported_outputs, set[str])
assert_type(ADAPTERS_MANAGER.register(PandasAdapter()), None)
assert_type(ADAPTERS_MANAGER.register(_CustomAdapter()), None)

ADAPTERS_MANAGER.register(PandasAdapter)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
pandas_adapter.rename_columns(X, [1, 2])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the helper functions

assert_type(_get_adapter_from_container(X), ContainerAdapterProtocol)
assert_type(_get_container_adapter("transform"), ContainerAdapterProtocol | None)
assert_type(_get_container_adapter("transform", transformer), ContainerAdapterProtocol | None)
assert_type(_get_output_config("transform")["dense"], str)
assert_type(_get_output_config("transform", estimator=transformer)["dense"], str)
assert_type(_wrap_data_with_container("transform", X, X, transformer), Any)
assert_type(_wrap_method_output(_Transformer.transform, "transform")(transformer, X), Any)
assert_type(_auto_wrap_is_configured(transformer), bool)
assert_type(_auto_wrap_is_configured(None), bool)

_get_output_config("predict")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_get_output_config("transform")["sparse"]  # type: ignore[typeddict-item]  # pyright: ignore[reportGeneralTypeIssues]  # pyrefly: ignore[bad-typed-dict-key]
_wrap_method_output(_Transformer.transform, "transform")(transformer)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

###
# _SetOutputMixin

assert_type(transformer.set_output(), _Transformer)
assert_type(transformer.set_output(transform="default"), _Transformer)
assert_type(transformer.set_output(transform=None), _Transformer)
assert_type(_EstimatorWithSetOutput().set_output(transform="default"), _EstimatorWithSetOutput)
# with a dataframe as the output, `transform` no longer returns what its annotation says
assert_type(transformer.set_output(transform="pandas"), Any)
assert_type(transformer.set_output(transform="polars"), Any)
assert_type(_EstimatorNoSetOutput._sklearn_auto_wrap_output_keys, set[str])
assert_type(_EstimatorManyKeys()._sklearn_auto_wrap_output_keys, set[str])

transformer.set_output("pandas")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
transformer.set_output(transform="numpy")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

class _InvalidKeys(_SetOutputMixin, auto_wrap_output_keys=["transform"]): ...  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportGeneralTypeIssues]  # pyrefly: ignore[bad-argument-type]

###
# _safe_set_output

assert_type(_safe_set_output(transformer), _Transformer | None)
assert_type(_safe_set_output(transformer, transform="pandas"), _Transformer | None)
assert_type(_safe_set_output(estimator, transform=None), BaseEstimator | None)

_safe_set_output(transformer, "pandas")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
_safe_set_output(transformer, transform="numpy")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
