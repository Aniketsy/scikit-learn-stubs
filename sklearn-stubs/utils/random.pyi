from collections.abc import Sequence

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import scipy.sparse as sp

from sklearn._typing import Int, ToRandomState

# NOTE: This is not in `__all__`, but scikit-learn itself and other projects import it from here.
from sklearn.utils import check_random_state as check_random_state
from sklearn.utils._random import sample_without_replacement

__all__ = ["sample_without_replacement"]

# NOTE: The items of `classes` are converted in place, so it has to be a list.
def _random_choice_csc[ClassesT: onp.ToArray1D[int, npc.signedinteger]](
    n_samples: Int,
    classes: list[ClassesT],
    class_probability: Sequence[onp.ToFloat1D] | None = None,
    random_state: ToRandomState | None = None,
) -> sp.csc_matrix[np.intp] | sp.csc_array[np.intp]: ...
