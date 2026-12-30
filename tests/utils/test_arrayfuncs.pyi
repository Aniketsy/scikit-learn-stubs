from typing import Any, assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp

from sklearn.utils.arrayfuncs import _all_with_any_reduction_axis_1, cholesky_delete, min_pos

x: onp.Array1D[np.float64]
x32: onp.Array1D[np.float32]
x_int: onp.Array1D[np.int64]
x_half: onp.Array1D[np.float16]
x_any: npt.NDArray[np.float64]
X: onp.Array2D[np.float64]
X32: onp.Array2D[np.float32]
X_half: onp.Array2D[np.float16]
X_int: onp.Array2D[np.int64]
X_uint: onp.Array2D[np.uint8]
X_bool: onp.Array2D[np.bool]
X_any: npt.NDArray[np.float32]
np_int: np.int64
np_float: np.float32
unknown: Any

###
# min_pos

assert_type(min_pos(x), float)
assert_type(min_pos(X=x32), float)
assert_type(min_pos(x_any), float)
assert_type(min_pos((1 - x) / (2 - x)), float)
assert_type(min_pos(unknown), float)
# integers have to be converted first
assert_type(min_pos(x_int.astype(np.float64)), float)
min_pos(x_int)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

min_pos()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
min_pos(x, 0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
min_pos(x, axis=0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
min_pos([0.0, -1.0, 2.0])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_pos(2.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_pos(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_pos(X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_pos(x_half)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
min_pos(x > 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# _all_with_any_reduction_axis_1

assert_type(_all_with_any_reduction_axis_1(X, 0), bool)
assert_type(_all_with_any_reduction_axis_1(X32, 0.5), bool)
assert_type(_all_with_any_reduction_axis_1(array=X_int, value=np_int), bool)
assert_type(_all_with_any_reduction_axis_1(X_any, value=np_float), bool)

_all_with_any_reduction_axis_1(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_all_with_any_reduction_axis_1(value=0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_all_with_any_reduction_axis_1(X, 0, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
_all_with_any_reduction_axis_1(X, 0, axis=1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
_all_with_any_reduction_axis_1(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_all_with_any_reduction_axis_1(X, "0")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_all_with_any_reduction_axis_1(X, 1j)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_all_with_any_reduction_axis_1(X, x)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_all_with_any_reduction_axis_1(None, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_all_with_any_reduction_axis_1([[0.0, 1.0]], 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_all_with_any_reduction_axis_1(x, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_all_with_any_reduction_axis_1(X_half, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_all_with_any_reduction_axis_1(X_uint, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_all_with_any_reduction_axis_1(X_bool, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# cholesky_delete

assert_type(cholesky_delete(X, 0), None)
assert_type(cholesky_delete(L=X32, go_out=np_int), None)
assert_type(cholesky_delete(X_any, 1), None)

cholesky_delete(X)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
cholesky_delete(go_out=0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
cholesky_delete(X, 0, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
cholesky_delete(X, 0, copy=False)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
cholesky_delete(X, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cholesky_delete(X, "0")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cholesky_delete(X, 1.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cholesky_delete(X, [0, 1])  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cholesky_delete(X, x_int)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cholesky_delete(None, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cholesky_delete([[1.0, 0.0], [0.0, 1.0]], 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cholesky_delete(x, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cholesky_delete(X_int, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cholesky_delete(X_half, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
cholesky_delete(X, 0).sum()  # type: ignore[attr-defined, func-returns-value]  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # pyrefly: ignore[missing-attribute]
