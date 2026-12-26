import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from sklearn._typing import Int, Sparse

# NOTE: This is a function of a Cython module, which reads the `shape` of the contingency matrix. So that has to be an
# array or a sparse matrix: a list of lists is not converted. `n_samples` is declared as a 64-bit integer there.
def expected_mutual_information(
    contingency: onp.Array2D[npc.floating | npc.integer | np.bool] | Sparse, n_samples: Int
) -> float: ...
