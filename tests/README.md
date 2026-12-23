# Type-testing `scikit-learn-stubs`

The stubs are tested with `.pyi` files, which follow the layout of scikit-learn's own test suite.
These are never executed. Instead, they are "run" by type-checking them with mypy, basedpyright, and pyrefly:

```shell
just typetest
```

To check a single test, pass it to the recipe of a type-checker, e.g. `just mypy tests/test_config.pyi`.
Use the recipe instead of running `uv run mypy tests` directly: the recipe first installs the stubs non-editable,
because mypy otherwise uses the installed scikit-learn sources for the top-level `sklearn` module.

## Positive tests

The type-test equivalent of `assert` in a unit-test is [`typing.assert_type`][assert_type].
It validates that the type of an expression is *exactly* the type that we expect:

```pyi
from typing import Literal, assert_type

from sklearn import get_config, set_config

assert_type(set_config(assume_finite=True), None)
assert_type(get_config()["display"], Literal["text", "diagram"])
```

## Negative tests

To validate that invalid input is rejected, each of the type-checkers is told which error to expect, using its own ignore comment:

```pyi
set_config(display="html")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
```

If the input is accepted after all, the ignore comments are no longer needed, which the type-checkers are configured to report as an error:

- mypy has [`warn_unused_ignores`][mypy-warn-ignore] enabled through `strict = true`,
- basedpyright has [`reportUnnecessaryTypeIgnoreComment = true`][bpr-rules] and [`enableTypeIgnoreComments = false`][bpr-rules], and
- pyrefly has [`unused-ignore = "error"`][pyrefly-errors] and only looks at its own comments because of `enabled-ignores = ["pyrefly"]`.

[assert_type]: https://docs.python.org/3/library/typing.html#typing.assert_type
[bpr-rules]: https://docs.basedpyright.com/latest/configuration/config-files/#type-check-rule-overrides
[mypy-warn-ignore]: https://mypy.readthedocs.io/en/stable/config_file.html#confval-warn_unused_ignores
[pyrefly-errors]: https://pyrefly.org/en/docs/error-kinds/
