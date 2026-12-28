from typing import assert_type

import numpy as np
import optype.numpy as onp

from sklearn._typing import Bool
from sklearn.utils import murmurhash3_32
from sklearn.utils.murmurhash import (
    _murmurhash3_bytes_array_s32,
    _murmurhash3_bytes_array_u32,
    murmurhash3_bytes_s32,
    murmurhash3_bytes_u32,
    murmurhash3_int_s32,
    murmurhash3_int_u32,
)

keys: onp.Array1D[np.int32]
keys_2d: onp.Array2D[np.int32]
keys_int64: onp.Array1D[np.int64]
names: list[str]
np_int32: np.int32
np_int: np.int64
flag: Bool
# the type of both `True` and `False`
flag_bool: bool

###
# The hash of a number or of a string is a number,

assert_type(murmurhash3_32(3), int)
assert_type(murmurhash3_32(np_int32), int)
assert_type(murmurhash3_32("spam"), int)
assert_type(murmurhash3_32(b"spam", 42), int)
assert_type(murmurhash3_32("spam", 42, True), int)
assert_type(murmurhash3_32(key="spam", seed=np_int, positive=flag), int)

# and that of an array is an array of the same shape, which has another dtype with `positive`
assert_type(murmurhash3_32(keys), onp.Array1D[np.int32])
assert_type(murmurhash3_32(keys_2d, 42), onp.Array2D[np.int32])
assert_type(murmurhash3_32(keys, np_int, False), onp.Array1D[np.int32])
assert_type(murmurhash3_32(key=keys, seed=np_int, positive=False), onp.Array1D[np.int32])
assert_type(murmurhash3_32(keys, 42, True), onp.Array1D[np.uint32])
assert_type(murmurhash3_32(keys_2d, np_int, True), onp.Array2D[np.uint32])
assert_type(murmurhash3_32(keys, positive=True), onp.Array1D[np.uint32])
assert_type(murmurhash3_32(keys_2d, positive=True), onp.Array2D[np.uint32])
assert_type(murmurhash3_32(key=keys_2d, seed=np_int, positive=True), onp.Array2D[np.uint32])
assert_type(murmurhash3_32(keys, positive=flag), onp.Array1D[np.int32 | np.uint32])
assert_type(murmurhash3_32(keys, positive=flag_bool), onp.Array1D[np.int32 | np.uint32])
assert_type(murmurhash3_32(keys_2d, 42, flag), onp.Array2D[np.int32 | np.uint32])
assert_type(murmurhash3_32(keys_2d, 42, flag_bool), onp.Array2D[np.int32 | np.uint32])
assert_type(murmurhash3_32(key=keys, seed=np_int, positive=flag), onp.Array1D[np.int32 | np.uint32])

murmurhash3_32()  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
murmurhash3_32(positive=True)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[no-matching-overload]
murmurhash3_32(0.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
murmurhash3_32(None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
murmurhash3_32(names)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
# the only integers of numpy that are supported are those with 32 bits
murmurhash3_32(np_int)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
murmurhash3_32(keys_int64)  # type: ignore[arg-type]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
murmurhash3_32("spam", 0.5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
murmurhash3_32("spam", 42, "yes")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
murmurhash3_32(keys, seed="42")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]
murmurhash3_32(keys, positive=None)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]  # pyrefly: ignore[no-matching-overload]

###
# the functions for one kind of key

assert_type(murmurhash3_int_u32(3, 42), int)
assert_type(murmurhash3_int_u32(key=np_int, seed=np_int), int)
assert_type(murmurhash3_int_s32(3, 42), int)
assert_type(murmurhash3_int_s32(key=np_int, seed=np_int), int)
assert_type(murmurhash3_bytes_u32(b"spam", 42), int)
assert_type(murmurhash3_bytes_u32(key=b"spam", seed=np_int), int)
assert_type(murmurhash3_bytes_s32(b"spam", 42), int)
assert_type(murmurhash3_bytes_s32(key=b"spam", seed=np_int), int)
assert_type(_murmurhash3_bytes_array_u32(keys, 42), onp.Array1D[np.uint32])
assert_type(_murmurhash3_bytes_array_u32(key=keys, seed=np_int), onp.Array1D[np.uint32])
assert_type(_murmurhash3_bytes_array_s32(keys, 42), onp.Array1D[np.int32])
assert_type(_murmurhash3_bytes_array_s32(key=keys, seed=np_int), onp.Array1D[np.int32])

murmurhash3_int_u32(3)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
murmurhash3_int_u32("spam", 42)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
murmurhash3_int_u32(3, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
murmurhash3_int_s32(3)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
murmurhash3_int_s32("spam", 42)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
murmurhash3_int_s32(3, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
murmurhash3_bytes_u32(b"spam")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
murmurhash3_bytes_u32("spam", 42)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
murmurhash3_bytes_u32(b"spam", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
murmurhash3_bytes_s32(b"spam")  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
murmurhash3_bytes_s32("spam", 42)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
murmurhash3_bytes_s32(b"spam", None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_murmurhash3_bytes_array_u32(keys)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_murmurhash3_bytes_array_u32(keys_int64, 42)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_murmurhash3_bytes_array_u32(keys, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_murmurhash3_bytes_array_s32(keys)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_murmurhash3_bytes_array_s32(keys_2d, 42)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_murmurhash3_bytes_array_s32(keys, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
