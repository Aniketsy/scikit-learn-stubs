from _typeshed import Incomplete
from typing import Any, Self, override

import optype.numpy as onp

from sklearn._typing import ToLabel1D
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils._tags import Tags

__all__ = ["LabelEncoder"]

# NOTE: The encoded labels are integers, but their dtype is annotated as `Any`, because they often replace the labels: with the
# exact dtype, `y = encoder.fit_transform(y)` would be reported if `y` holds e.g. strings.
class LabelEncoder(TransformerMixin, BaseEstimator, auto_wrap_output_keys=None):
    # NOTE: This has the dtype of the labels, and so has the result of `inverse_transform`.
    classes_: onp.Array1D[Any]

    def fit(self, /, y: ToLabel1D) -> Self: ...
    # NOTE: This is not compatible with the method of the `TransformerMixin`: it encodes the labels `y`, so there is no `X`.
    @override
    def fit_transform(self, /, y: ToLabel1D) -> onp.Array1D[Any]: ...  # type: ignore[override]  # ty: ignore[incompatible-method-override]
    def transform(self, /, y: ToLabel1D) -> onp.Array1D[Any]: ...
    def inverse_transform(self, /, y: onp.ToInt1D) -> onp.Array1D[Any]: ...

    #
    @override
    def __sklearn_tags__(self, /) -> Tags: ...

# Marks this stub as incomplete, so that the names that aren't stubbed yet (e.g. `LabelBinarizer`) resolve to `Any`.
# TODO: remove this once all of `sklearn.preprocessing._label` is stubbed
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
