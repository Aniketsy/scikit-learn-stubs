from collections.abc import Callable, Mapping
from typing import Any, Concatenate, Literal, Self, override

import numpy as np
import optype.numpy as onp

from sklearn._config import _TransformOutput
from sklearn._typing import Bool, ToStr1D
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils._repr_html.estimator import _VisualBlock
from sklearn.utils._tags import Tags

# `callable`: the function that transforms the data. It is called as `func(X, **kw_args)`.
# NOTE: The second member also accepts a function with other required parameters, which get their values from `kw_args`.
# The first one is there for mypy, which cannot infer the type of a lambda from the second one alone.
type _Func = Callable[[Any], Any] | Callable[Concatenate[Any, ...], Any]

# `callable`: the function that returns the names of the new features. It is called with the transformer and with the names
# of the features that go in.
# NOTE: The names that go in are `Any`. They are an array of `str`, or `None` if the transformer does not know them.
# This way, a function that annotates them as a `Sequence[str]` or as a `np.ndarray` is accepted.
type _FeatureNamesOut[TransformerT] = Callable[[TransformerT, Any], ToStr1D]

###

def _identity[T](X: T) -> T: ...

# NOTE: The results are `Any`, because they depend on `func` and on the data. For example, `np.log1p` returns a dataframe for
# a dataframe, and an array for a list.
class FunctionTransformer(TransformerMixin, BaseEstimator):
    _parameter_constraints: dict[str, Any] = ...

    # NOTE: These two are a plain `Callable`, so that they can be called with keywords, as in `self.func(X, **self.kw_args)`.
    func: Callable[..., Any] | None
    inverse_func: Callable[..., Any] | None
    validate: Bool
    accept_sparse: Bool
    check_inverse: Bool
    feature_names_out: _FeatureNamesOut[Self] | Literal["one-to-one"] | None
    kw_args: dict[str, Any] | None
    inv_kw_args: dict[str, Any] | None

    # NOTE: `fit` does not set `n_features_in_` if it cannot tell the number of features, e.g. for a list of texts.
    n_features_in_: int
    feature_names_in_: onp.Array1D[np.object_]

    def __init__(
        self,
        /,
        func: _Func | None = None,
        inverse_func: _Func | None = None,
        *,
        validate: Bool = False,
        accept_sparse: Bool = False,
        check_inverse: Bool = True,
        feature_names_out: _FeatureNamesOut[Self] | Literal["one-to-one"] | None = None,
        kw_args: dict[str, Any] | None = None,
        inv_kw_args: dict[str, Any] | None = None,
    ) -> None: ...

    #
    def _check_inverse_transform(self, /, X: Any) -> None: ...

    # NOTE: The data is `Any`, because `func` decides on what it accepts. Without `validate`, this can be any object.
    def fit(self, /, X: Any, y: Any = None) -> Self: ...
    def transform(self, /, X: Any) -> Any: ...
    # NOTE: The real class inherits this method. `**fit_params` is left out, because `fit` takes no other arguments.
    @override
    def fit_transform(self, /, X: Any, y: Any = None) -> Any: ...
    def inverse_transform(self, /, X: Any) -> Any: ...

    # NOTE: This method only exists if `feature_names_out` is not `None`.
    def get_feature_names_out(self, /, input_features: ToStr1D | None = None) -> onp.Array1D[np.object_]: ...

    #
    def _transform(self, /, X: Any, func: Callable[..., Any] | None = None, kw_args: Mapping[str, Any] | None = None) -> Any: ...
    def __sklearn_is_fitted__(self, /) -> bool: ...
    @override
    def __sklearn_tags__(self, /) -> Tags: ...

    # NOTE: The results are `Any` anyway, so this returns the transformer for a dataframe output as well.
    @override
    def set_output(self, /, *, transform: _TransformOutput | None = None) -> Self: ...
    def _get_function_name(self, /) -> str: ...
    def _sk_visual_block_(self, /) -> _VisualBlock: ...
