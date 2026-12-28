from collections.abc import Generator, Iterator
from typing import assert_type

import numpy as np

from sklearn.utils import gen_batches, gen_even_slices
from sklearn.utils._chunking import chunk_generator, get_chunk_n_rows

lines: Iterator[str]
names: list[str]
np_int: np.int64
np_float: np.float32

###
# `gen_batches` gives slices of the same size, and `gen_even_slices` a number of them.

assert_type(gen_batches(7, 3), Generator[slice[int, int, None]])
assert_type(gen_batches(7, 3, min_batch_size=2), Generator[slice[int, int, None]])
assert_type(gen_batches(n=np_int, batch_size=np_int, min_batch_size=np_int), Generator[slice[int, int, None]])
assert_type([names[batch] for batch in gen_batches(len(names), 2)], list[list[str]])
assert_type(next(gen_batches(7, 3)).stop, int)

gen_batches(7)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
gen_batches(7.0, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
gen_batches(7, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
gen_batches(7, 3, min_batch_size=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# this can only be passed by keyword
gen_batches(7, 3, 2)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

assert_type(gen_even_slices(10, 3), Generator[slice[int, int, None]])
assert_type(gen_even_slices(10, 3, n_samples=None), Generator[slice[int, int, None]])
assert_type(gen_even_slices(n=np_int, n_packs=np_int, n_samples=np_int), Generator[slice[int, int, None]])
assert_type([names[pack] for pack in gen_even_slices(len(names), 2)], list[list[str]])

gen_even_slices(10)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
gen_even_slices(10.0, 3)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
gen_even_slices(10, "auto")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
gen_even_slices(10, 3, n_samples=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
gen_even_slices(10, 3, 8)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# `chunk_generator` collects the items of an iterator in lists.

assert_type(chunk_generator(lines, 100), Generator[list[str]])
assert_type(chunk_generator(gen=iter(names), chunksize=np_int), Generator[list[str]])
assert_type(chunk_generator((len(name) for name in names), 2), Generator[list[int]])

chunk_generator(lines)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
chunk_generator(lines, 2.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# a list would give its first items again and again
chunk_generator(names, 2)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

###
# The number of rows that fit into the working memory.

assert_type(get_chunk_n_rows(1024), int)
assert_type(get_chunk_n_rows(row_bytes=np_float, max_n_rows=np_int, working_memory=np_float), int)
assert_type(get_chunk_n_rows(8 * len(names), max_n_rows=100, working_memory=0.5), int)
assert_type(get_chunk_n_rows(np_int, max_n_rows=None, working_memory=None), int)
assert_type(get_chunk_n_rows(1024, working_memory=np_int), int)

get_chunk_n_rows()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
get_chunk_n_rows("1 MB")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
get_chunk_n_rows(1024, max_n_rows=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
get_chunk_n_rows(1024, working_memory="1 MB")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
get_chunk_n_rows(1024, 100)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
