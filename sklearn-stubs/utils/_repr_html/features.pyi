from collections.abc import Sequence
from typing import Final

import numpy as np
import optype.numpy as onp

_MAX_DISPLAY_FEATURES: Final = 100

def _features_html(features: Sequence[str] | onp.Array1D[np.object_ | np.str_], is_fitted_css_class: str = "") -> str: ...
