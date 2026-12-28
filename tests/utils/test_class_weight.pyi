from collections.abc import Mapping
from typing import assert_type

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

from sklearn.utils import compute_class_weight, compute_sample_weight

y: onp.Array1D[np.int64]
labels: list[str]
classes: onp.Array1D[np.int64]
class_names: onp.Array1D[np.str_]
sample_weight: onp.Array1D[np.float64]
np_float: np.float32
class_weight: Mapping[str, float]

# several outputs, with a column for each of them
Y: onp.Array2D[np.int64]
rows: list[list[int]]
Y_csr: sp.csr_array[np.int64]
Y_csc: sp.csc_matrix[np.int64]
indices: onp.Array1D[np.int64]
# a list with the weights for each output
weights_per_output: list[dict[int, float]]

###
# the weight of each class

assert_type(compute_class_weight("balanced", classes=classes, y=y), onp.Array1D[np.float64])
assert_type(compute_class_weight(None, classes=np.unique(y), y=[0, 1, 1, 2]), onp.Array1D[np.float64])
assert_type(compute_class_weight({0: 1, 1: 2.5, 2: np_float}, classes=classes, y=y), onp.Array1D[np.float64])
assert_type(
    compute_class_weight(class_weight=class_weight, classes=class_names, y=labels, sample_weight=None), onp.Array1D[np.float64]
)
assert_type(compute_class_weight("balanced", classes=classes, y=y, sample_weight=sample_weight), onp.Array1D[np.float64])
assert_type(compute_class_weight("balanced", classes=classes, y=y, sample_weight=[1, 0.5, 2, 1]), onp.Array1D[np.float64])

compute_class_weight(classes=classes, y=y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
compute_class_weight("balanced", classes=classes)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
compute_class_weight("balanced", y=y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
compute_class_weight("balance", classes=classes, y=y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
compute_class_weight([1, 2.5, 1], classes=classes, y=y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
compute_class_weight({0: [1, 2.5]}, classes=classes, y=y)  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]
# the classes have to be an array
compute_class_weight("balanced", classes=[0, 1, 2], y=y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
compute_class_weight("balanced", classes=classes, y=None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
compute_class_weight("balanced", classes=classes, y=rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
compute_class_weight("balanced", classes=classes, y=y, sample_weight="sample_weight")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
compute_class_weight("balanced", classes, y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-positional-argument]

###
# the weight of each sample

assert_type(compute_sample_weight("balanced", y), onp.Array1D[np.float64])
assert_type(compute_sample_weight(None, labels), onp.Array1D[np.float64])
assert_type(compute_sample_weight(class_weight=class_weight, y=labels, indices=None), onp.Array1D[np.float64])
assert_type(compute_sample_weight({0: 1, 1: 2.5, 2: np_float}, y), onp.Array1D[np.float64])
assert_type(compute_sample_weight("balanced", y, indices=indices), onp.Array1D[np.float64])
assert_type(compute_sample_weight("balanced", y, indices=[0, 1, 1]), onp.Array1D[np.float64])
# with several outputs, whose weights are multiplied
assert_type(compute_sample_weight("balanced", Y), onp.Array1D[np.float64])
assert_type(compute_sample_weight("balanced", rows), onp.Array1D[np.float64])
assert_type(compute_sample_weight("balanced", Y_csr), onp.Array1D[np.float64])
assert_type(compute_sample_weight("balanced", Y_csc), onp.Array1D[np.float64])
assert_type(compute_sample_weight(weights_per_output, Y), onp.Array1D[np.float64])
assert_type(compute_sample_weight([{0: 1, 1: 5}, {0: 1, 1: 2.5}], rows), onp.Array1D[np.float64])
assert_type(compute_sample_weight([{0: 1, 1: 5}, "balanced"], rows), onp.Array1D[np.float64])
assert_type(compute_sample_weight([{0: 1, 1: 5}, None], rows), onp.Array1D[np.float64])

compute_sample_weight("balanced")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
compute_sample_weight(y=y)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
compute_sample_weight("balance", y)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
compute_sample_weight({0: [1, 2.5]}, y)  # type: ignore[dict-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-assignment]
# a tuple is not a list
compute_sample_weight(({0: 1, 1: 5}, {0: 1, 1: 1}), rows)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
compute_sample_weight("balanced", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
compute_sample_weight("balanced", y, indices=[0.5, 1.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
compute_sample_weight("balanced", y, indices)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
