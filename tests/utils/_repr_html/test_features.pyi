from typing import Literal, assert_type

import numpy as np
import optype.numpy as onp

from sklearn.utils._repr_html.features import _MAX_DISPLAY_FEATURES, _features_html

feature_names: onp.Array1D[np.object_]

assert_type(_MAX_DISPLAY_FEATURES, Literal[100])
assert_type(_features_html(["a", "b"]), str)
assert_type(_features_html(("a", "b"), "fitted"), str)
assert_type(_features_html(feature_names), str)
assert_type(_features_html(feature_names, is_fitted_css_class="fitted"), str)

_features_html()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
_features_html([1, 2])  # type: ignore[list-item]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
