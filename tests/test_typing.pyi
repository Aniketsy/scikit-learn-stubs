from typing import assert_type

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

from sklearn._typing import Bool, Float, Int, Label, Sparse, ToFloat1D2D, ToLabel1D, ToLabel1DOrIndicator, ToRandomState, ToStr1D

# Functions whose parameters are annotated in the way that the "Typing conventions" in `CONTRIBUTING.md` describe.
def _flag(copy: Bool) -> None: ...
def _integer(max_iter: Int) -> None: ...
def _number(tol: Float) -> None: ...
def _verbose(verbose: Int | Bool) -> None: ...
def _random_state(random_state: ToRandomState | None) -> None: ...
def _label(pos_label: Label) -> None: ...
def _labels(y: ToLabel1D) -> None: ...
def _labels_or_indicator(y: ToLabel1DOrIndicator) -> None: ...
def _names(feature_names: ToStr1D) -> None: ...
def _sparse(X: Sparse) -> None: ...
def _data(X: onp.ToFloat2D | Sparse) -> None: ...
def _targets(y: ToFloat1D2D) -> None: ...

X: onp.Array2D[np.float64]
y: onp.Array1D[np.int64]
y_str: onp.Array1D[np.str_]
y_object: onp.Array1D[np.object_]
y_complex: onp.Array1D[np.complex128]

X_csr_matrix: sp.csr_matrix[np.float64]
X_coo_array: sp.coo_array[np.float32]
# without a known format or dtype
X_sparse_matrix: sp.spmatrix
X_sparse_array: sp.sparray

###
# Bool

_flag(True)
_flag(np.True_)
_flag(np.bool(False))
# e.g. the result of a comparison, or of `np.any`
_flag(np.float64(0.5) > 0)
_flag(np.any(X > 0.5))

# an integer is not a flag
_flag(1)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_flag(np.int64(1))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_flag("yes")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_flag(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# Int

_integer(100)
_integer(True)
_integer(np.int64(100))
_integer(np.uint8(100))
# e.g. the number of samples, or the result of `np.argmax` or of `np.count_nonzero`
_integer(len(y))
_integer(X.shape[0])
_integer(np.argmax(y))
_integer(np.count_nonzero(y))

_integer(1.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_integer(np.float64(1.0))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# a `bool` is an integer, but a `np.bool` is not
_integer(np.True_)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_integer("100")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_integer(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# Float

_number(1e-4)
_number(np.float64(1e-4))
_number(np.float32(1e-4))
# the integers are real numbers as well
_number(1)
_number(np.int64(1))
# e.g. the result of `np.mean`
_number(np.mean(X))

_number(np.True_)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_number(1j)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_number(np.complex128(1))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_number("1e-4")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_number(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# the two together, like `verbose`

_verbose(0)
_verbose(True)
_verbose(np.int64(2))
_verbose(np.True_)

_verbose(1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_verbose("high")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ToRandomState

_random_state(None)
_random_state(0)
_random_state(np.int64(42))
_random_state(np.random.RandomState(0))

# scikit-learn does not accept the generators of numpy
_random_state(np.random.default_rng(0))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_random_state(0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_random_state("0")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# Label

_label(1)
_label(0.5)
_label(True)
_label("spam")
_label(np.int64(1))
_label(np.float32(0.5))
_label(np.True_)
_label(np.str_("spam"))

_label(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_label(b"spam")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_label(1j)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_label(["spam"])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ToLabel1D

_labels(y)
_labels(y_str)
_labels(y_object)
_labels(y > 0)
_labels([0, 1, 1])
_labels((0, 1, 1))
_labels([True, False, True])
_labels(["spam", "ham", "spam"])
_labels(["spam", 0, "ham"])
_labels(range(3))

_labels(y_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels([[0, 1], [1, 0]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels([0, None, 1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels(0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ToLabel1DOrIndicator

_labels_or_indicator(y)
_labels_or_indicator(y_str)
_labels_or_indicator(y_object)
_labels_or_indicator([0, 1, 1])
_labels_or_indicator([True, False, True])
_labels_or_indicator(["spam", "ham", "spam"])
_labels_or_indicator(range(3))
# a label indicator matrix has a row for each sample, and a column for each label
_labels_or_indicator(X > 0.5)
_labels_or_indicator([[0, 1], [1, 1]])
_labels_or_indicator([[True, False], [True, True]])
_labels_or_indicator([y, y])
# the rows of a list can hold different kinds of numbers
_labels_or_indicator([[0, 1.0], [1, 1]])
_labels_or_indicator([[0, 1], [True, False]])
# NOTE: A list that mixes labels and rows is accepted as well, see the note in `sklearn-stubs/_typing.pyi`.
_labels_or_indicator([0, [1, 1]])

# the labels of an indicator matrix are numbers, and there are at most two dimensions
_labels_or_indicator([["spam", "ham"], ["ham", "spam"]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_or_indicator([[[0, 1]]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_or_indicator(y_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_or_indicator([0, None, 1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_or_indicator(X_csr_matrix)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_or_indicator(0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_labels_or_indicator(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ToStr1D

_names(["a", "b"])
_names(("a", "b"))
_names(y_str)
_names(y_object)

# the names are documented as strings, which scikit-learn itself does not check
_names([0, 1])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_names([["a"], ["b"]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_names(y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_names(0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_names(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# Sparse

_sparse(X_csr_matrix)
_sparse(X_coo_array)
_sparse(X_sparse_matrix)
_sparse(X_sparse_array)
_sparse(sp.csr_matrix(X))
_sparse(sp.csc_array(X))

_sparse(X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sparse([[0.5, 1.5]])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sparse(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# an array-like or a sparse matrix

_data(X)
_data([[0.5, 1.5], [2.5, 3.5]])
_data([[0, 1], [2, 3]])
_data(X_csr_matrix)
_data(X_coo_array)
_data(X_sparse_matrix)
_data(sp.csr_array(X))

# the data has two dimensions, and it is numeric
_data([0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_data([["a", "b"]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_data(y_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_data(0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_data(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# ToFloat1D2D

_targets(y)
_targets(X)
_targets([0.5, 1.5])
_targets((0, 1, 1))
_targets(range(3))
_targets([[0.5, 1.5], [2.5, 3.5]])
_targets([y, y])
# the rows of a list can hold different kinds of numbers
_targets([[0.5, 1.5], [0, 1]])
_targets([[0.5, 1], [-1, 1], [7, -6]])
# NOTE: A list that mixes numbers and rows is accepted as well, see the note in `sklearn-stubs/_typing.pyi`.
_targets([0.5, [1.5, 2.5]])

# there are at most two dimensions, and the values are numeric
_targets([[[0.5, 1.5]]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_targets(["a", "b"])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_targets([["a", "b"]])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_targets(y_complex)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_targets(X_csr_matrix)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_targets(0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_targets(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# An estimator stores its parameters as they are, so its attributes are annotated in the same way. These can be used like
# the numbers of Python.

max_iter: Int
tol: Float
copy: Bool

assert_type(range(max_iter), range)
assert_type([0.5] * max_iter, list[float])
assert_type(int(max_iter), int)
assert_type(float(tol), float)
assert_type(bool(copy), bool)
assert_type(f"{max_iter} iterations, tol={tol:.3g}", str)
