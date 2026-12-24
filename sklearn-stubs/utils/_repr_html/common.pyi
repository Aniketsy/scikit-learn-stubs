from collections.abc import Mapping
from typing import Any

# NOTE: `estimator_class` is `None` in case of a `ParamsDict` or `AttrsDict` that was created without an estimator class.
def generate_link_to_param_doc(estimator_class: type[object] | None, param_name: str, doc_link: str) -> str | None: ...

# NOTE: This returns a `sklearn.externals._numpydoc.docscrape.NumpyDocString`, which maps the names of the docstring
# sections to their parsed content.
def scrape_estimator_docstring(docstring: str) -> Mapping[str, Any]: ...
def get_docstring(estimator_class: type[object] | None, section_name: str, item: str) -> str | None: ...
