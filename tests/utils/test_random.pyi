from typing import assert_type

import numpy as np
import optype.numpy as onp
import scipy.sparse as sp

from sklearn.utils._random import (
    _our_rand_r_py,
    _sample_without_replacement_check_input,
    _sample_without_replacement_with_pool,
    _sample_without_replacement_with_reservoir_sampling,
    _sample_without_replacement_with_tracking_selection,
)
from sklearn.utils.random import _random_choice_csc, check_random_state, sample_without_replacement

X: onp.Array2D[np.float64]
np_int: np.int64
rng: np.random.RandomState
generator: np.random.Generator

###
# sample_without_replacement

assert_type(sample_without_replacement(100, 5), onp.Array1D[np.intp])
assert_type(sample_without_replacement(100, 5, "pool", 0), onp.Array1D[np.intp])
assert_type(sample_without_replacement(100, 5, "auto", None), onp.Array1D[np.intp])
assert_type(
    sample_without_replacement(X.shape[0], n_samples=5, method="tracking_selection", random_state=np_int), onp.Array1D[np.intp]
)
assert_type(
    sample_without_replacement(n_population=np_int, n_samples=np_int, method="reservoir_sampling", random_state=rng),
    onp.Array1D[np.intp],
)
# the numbers can be used as the indices of the rows
assert_type(X[sample_without_replacement(100, 5)], onp.ArrayND[np.float64])

sample_without_replacement()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
sample_without_replacement(100)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
sample_without_replacement(n_samples=5)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
sample_without_replacement("100", 5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sample_without_replacement(None, 5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sample_without_replacement(X, 5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sample_without_replacement(100, "5")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sample_without_replacement(100, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sample_without_replacement(100, X)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# scikit-learn cuts off a float: these are 28 numbers, and not 29
sample_without_replacement(100, 0.29 * 100)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sample_without_replacement(100.0, 5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sample_without_replacement(100, 5, "permutation")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sample_without_replacement(100, 5, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
# the method comes before the random state
sample_without_replacement(100, 5, 0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sample_without_replacement(100, 5, random_state=generator)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sample_without_replacement(100, 5, random_state="0")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sample_without_replacement(100, 5, random_state=0.5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
sample_without_replacement(100, 5, seed=0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[unexpected-keyword]
sample_without_replacement(100, 5, "auto", 0, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# `check_random_state` is imported from here by scikit-learn itself and by other projects

assert_type(check_random_state(0), np.random.RandomState)

###
# _random_choice_csc

classes: list[onp.Array1D[np.int64]]
probabilities: list[onp.Array1D[np.float64]]
strings: list[onp.Array1D[np.str_]]
floats: list[onp.Array1D[np.float64]]
unsigned: list[onp.Array1D[np.uint8]]

assert_type(_random_choice_csc(100, classes), sp.csc_matrix[np.intp] | sp.csc_array[np.intp])
assert_type(_random_choice_csc(100, classes, probabilities, 0), sp.csc_matrix[np.intp] | sp.csc_array[np.intp])
assert_type(_random_choice_csc(np_int, classes, tuple(probabilities), rng), sp.csc_matrix[np.intp] | sp.csc_array[np.intp])
assert_type(
    _random_choice_csc(
        n_samples=100, classes=[[0, 1], [0, 1, 2]], class_probability=[[0.5, 0.5], [0.6, 0.1, 0.3]], random_state=np_int
    ),
    sp.csc_matrix[np.intp] | sp.csc_array[np.intp],
)
_random_choice_csc(100, [np.array([0, 1]), np.array([0, 1, 2])], None, None)

_random_choice_csc(100)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_random_choice_csc(100.0, classes)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_random_choice_csc("100", classes)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_random_choice_csc(100, None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_random_choice_csc(100, [0, 1])  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
# the classes are converted in place
_random_choice_csc(100, tuple(classes))  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_random_choice_csc(100, strings)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
_random_choice_csc(100, floats)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
_random_choice_csc(100, unsigned)  # type: ignore[type-var]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-specialization]
_random_choice_csc(100, classes, [0.5, 0.5])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_random_choice_csc(100, classes, strings)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_random_choice_csc(100, classes, probabilities, generator)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_random_choice_csc(100, classes, probabilities, 0, 1)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

###
# _random

assert_type(_sample_without_replacement_with_tracking_selection(100, 5), onp.Array1D[np.intp])
assert_type(_sample_without_replacement_with_tracking_selection(100, np_int, np_int), onp.Array1D[np.intp])
assert_type(
    _sample_without_replacement_with_tracking_selection(n_population=100, n_samples=5, random_state=rng), onp.Array1D[np.intp]
)
assert_type(_sample_without_replacement_with_pool(100, 5), onp.Array1D[np.intp])
assert_type(_sample_without_replacement_with_pool(100, np_int, np_int), onp.Array1D[np.intp])
assert_type(_sample_without_replacement_with_pool(n_population=100, n_samples=5, random_state=rng), onp.Array1D[np.intp])
assert_type(_sample_without_replacement_with_reservoir_sampling(100, 5), onp.Array1D[np.intp])
assert_type(_sample_without_replacement_with_reservoir_sampling(100, np_int, np_int), onp.Array1D[np.intp])
assert_type(
    _sample_without_replacement_with_reservoir_sampling(n_population=100, n_samples=5, random_state=rng), onp.Array1D[np.intp]
)
_sample_without_replacement_with_tracking_selection(100, 5, None)
_sample_without_replacement_with_pool(100, 5, None)
_sample_without_replacement_with_reservoir_sampling(100, 5, None)
_sample_without_replacement_check_input(100, 5)
_sample_without_replacement_check_input(n_population=100, n_samples=np_int)

# the size of the population has to be an `int`
_sample_without_replacement_with_tracking_selection(np_int, 5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sample_without_replacement_with_pool(np_int, 5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sample_without_replacement_with_reservoir_sampling(np_int, 5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sample_without_replacement_check_input(np_int, 5)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

_sample_without_replacement_with_tracking_selection(100)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_sample_without_replacement_with_tracking_selection(100, 5.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sample_without_replacement_with_tracking_selection(100, 5, generator)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sample_without_replacement_with_pool(100)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_sample_without_replacement_with_pool(100, 5.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sample_without_replacement_with_pool(100, 5, generator)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sample_without_replacement_with_reservoir_sampling(100)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_sample_without_replacement_with_reservoir_sampling(100, 5.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sample_without_replacement_with_reservoir_sampling(100, 5, generator)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sample_without_replacement_check_input(100)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_sample_without_replacement_check_input(100, 5.0)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_sample_without_replacement_check_input(100, 5, 0)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]

assert_type(_our_rand_r_py(0), int)
assert_type(_our_rand_r_py(seed=np_int), int)
_our_rand_r_py()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_our_rand_r_py(None)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
_our_rand_r_py("0")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
