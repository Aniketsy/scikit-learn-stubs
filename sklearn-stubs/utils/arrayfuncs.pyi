import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from sklearn._typing import Float, Int

type _Floating = np.float32 | np.float64

# NOTE: An array of integers raises a `TypeError`, although the example in the docstring passes one.
def min_pos(X: onp.Array1D[_Floating]) -> float: ...
def _all_with_any_reduction_axis_1(array: onp.Array2D[_Floating | npc.signedinteger], value: Float) -> bool: ...

# NOTE: This changes `L`.
def cholesky_delete(L: onp.Array2D[_Floating], go_out: Int) -> None: ...
