from collections.abc import Callable
from typing import Any, Literal

import optype.numpy as onp
import optype.numpy.compat as npc

from sklearn._typing import Int, Sparse

# NOTE: The keys of the result are the nodes that can be reached, and the values are the numbers of steps.
def single_source_shortest_path_length(
    graph: onp.ToFloat2D | Sparse, source: Int, *, cutoff: Int | None = None
) -> dict[int, int]: ...

# NOTE: This changes `graph` and returns it.
def _fix_connected_components[GraphT: Sparse](
    X: onp.Array2D[Any] | Sparse,
    graph: GraphT,
    n_connected_components: Int,
    component_labels: onp.Array1D[npc.integer],
    mode: Literal["connectivity", "distance"] = "distance",
    metric: str | Callable[..., onp.ToFloat] = "euclidean",
    **kwargs: object,
) -> GraphT: ...
