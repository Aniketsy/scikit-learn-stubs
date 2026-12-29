from typing import Literal

import numpy as np
import optype.numpy as onp

from sklearn._typing import Int, ToRandomState

# NOTE: The results are arrays of `np.intp` and not of `np.int64`, because on Windows the numbers can have 32 bits.

# NOTE: In the private functions, `n_population` has to be an `int`: an integer of numpy raises a `TypeError`.
def _sample_without_replacement_check_input(n_population: int, n_samples: Int) -> None: ...
def _sample_without_replacement_with_tracking_selection(
    n_population: int, n_samples: Int, random_state: ToRandomState | None = None
) -> onp.Array1D[np.intp]: ...
def _sample_without_replacement_with_pool(
    n_population: int, n_samples: Int, random_state: ToRandomState | None = None
) -> onp.Array1D[np.intp]: ...
def _sample_without_replacement_with_reservoir_sampling(
    n_population: int, n_samples: Int, random_state: ToRandomState | None = None
) -> onp.Array1D[np.intp]: ...
def sample_without_replacement(
    n_population: Int,
    n_samples: Int,
    method: Literal["auto", "tracking_selection", "reservoir_sampling", "pool"] = "auto",
    random_state: ToRandomState | None = None,
) -> onp.Array1D[np.intp]: ...
def _our_rand_r_py(seed: Int) -> int: ...
