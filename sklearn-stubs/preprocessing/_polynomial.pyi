from _typeshed import Incomplete
from itertools import chain
from typing import Any, Literal, Self, overload, override

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

from sklearn._typing import Bool, Int, Sparse, ToStr1D
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils._tags import Tags

__all__ = ["PolynomialFeatures"]

# The new features of sparse data: a sparse matrix, or a sparse array with `sklearn.set_config(sparse_interface="sparray")`
type _CSR = sp.csr_matrix[Any] | sp.csr_array[Any]
type _CSC = sp.csc_matrix[Any] | sp.csc_array[Any]

# NOTE: This gives the new features of one degree, for CSR data. It is `None` if there are none.
# scikit-learn does not read `cumulative_size` any more.
def _create_expansion(X: _CSR, interaction_only: Bool, deg: int, n_features: int, cumulative_size: int = 0) -> _CSR | None: ...

# NOTE: The new features are an array, or sparse if the data is sparse: CSC data stays CSC, and every other format becomes CSR.
# CSC data is sparse data as well, so its overload has to come first, and overlaps with the one for the other formats.
# If the format is not known, e.g. for a `sp.spmatrix`, the stub says CSR.
# Whether the result is a sparse matrix or a sparse array does not depend on the data, but on an option of scikit-learn:
# `sklearn.set_config(sparse_interface="sparray")` gives arrays, and the default gives matrices, also for a `csr_array`.
# So it is a union of the two. Its dtype is annotated as `Any`, for the same reason as for the `StandardScaler` in `_data.pyi`.
class PolynomialFeatures(TransformerMixin, BaseEstimator):
    _parameter_constraints: dict[str, Any] = ...

    degree: Int | tuple[Int, Int]
    interaction_only: Bool
    include_bias: Bool
    order: Literal["C", "F"]

    n_features_in_: int
    feature_names_in_: onp.Array1D[np.object_]
    n_output_features_: int

    # NOTE: The two degrees are stored as they were passed, so they can be e.g. a `np.int64`. `_n_out_full` is the number of
    # new features that a `min_degree` of 0 would give.
    _min_degree: Int
    _max_degree: Int
    _n_out_full: int

    # NOTE: `degree` is the largest degree, or the pair `(min_degree, max_degree)`. A list of two also works at runtime,
    # but only the tuple is documented.
    def __init__(
        self,
        /,
        degree: Int | tuple[Int, Int] = 2,
        *,
        interaction_only: Bool = False,
        include_bias: Bool = True,
        order: Literal["C", "F"] = "C",
    ) -> None: ...

    # NOTE: Each new feature is a product of features. `_combinations` gives, for each new feature, the numbers of the features
    # in its product, e.g. `(0, 0)` for the square of the first one. `_num_combinations` only counts the new features.
    @staticmethod
    def _combinations(
        n_features: int, min_degree: Int, max_degree: Int, interaction_only: Bool, include_bias: Bool
    ) -> chain[tuple[int, ...]]: ...
    @staticmethod
    def _num_combinations(
        n_features: int, min_degree: Int, max_degree: Int, interaction_only: Bool, include_bias: Bool
    ) -> int: ...

    # NOTE: This has one row for each new feature, with the exponent of each feature of the data.
    @property
    def powers_(self, /) -> onp.Array2D[np.intp]: ...
    def get_feature_names_out(self, /, input_features: ToStr1D | None = None) -> onp.Array1D[np.object_]: ...

    #
    def fit(self, /, X: onp.ToFloat2D | Sparse, y: Any = None) -> Self: ...

    #
    @overload
    def transform(self, /, X: onp.ToFloat2D) -> onp.Array2D[Any]: ...
    @overload
    def transform(self, /, X: _CSC) -> _CSC: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def transform(self, /, X: Sparse) -> _CSR: ...

    # NOTE: This method is inherited at runtime. Its `**fit_params` are left out, because `fit` does not accept any.
    @override
    @overload
    def fit_transform(self, /, X: onp.ToFloat2D, y: Any = None) -> onp.Array2D[Any]: ...
    @overload
    def fit_transform(self, /, X: _CSC, y: Any = None) -> _CSC: ...  # type: ignore[overload-overlap]  # pyright: ignore[reportOverlappingOverload]
    @overload
    def fit_transform(self, /, X: Sparse, y: Any = None) -> _CSR: ...

    #
    @override
    def __sklearn_tags__(self, /) -> Tags: ...

# Marks this stub as incomplete, so that the names that aren't stubbed yet (e.g. `SplineTransformer`) resolve to `Any`.
# TODO: remove this once all of `sklearn.preprocessing._polynomial` is stubbed
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
