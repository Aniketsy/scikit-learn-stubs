# scikit-learn-stubs

Unofficial type hints for [scikit-learn](https://github.com/scikit-learn/scikit-learn).

scikit-learn does not ship with type information. This package adds it, so that your editor and type-checker know what
each function accepts and returns. You don't have to change your code.

> [!WARNING]
> This is a work in progress. Most of scikit-learn is not typed yet, including models like `LogisticRegression`.
> They will be typed here soon 😉

## Example

```python
from sklearn.metrics import accuracy_score, confusion_matrix

y_true = [0, 1, 1]
y_pred = [0, 1, 0]

score = accuracy_score(y_true, y_pred)  # float
matrix = confusion_matrix(y_true, y_pred)  # 2-d array of integers

# Mistakes are found before you run the code:
accuracy_score(y_true)  # error: `y_pred` is missing
confusion_matrix(y_true, y_pred, normalize="rows")  # error: use "true", "pred", or "all"
```

Without this package, mypy does not know the type of `score` and `matrix`, and does not report the two mistakes.

## Installation

You need Python 3.12 or later, and scikit-learn 1.10. Install the package directly from GitHub:

```bash
pip install git+https://github.com/Aniketsy/scikit-learn-stubs.git
```

That's all: there is nothing to import. Run your type-checker as usual.

> [!NOTE]
> This package is not on PyPI yet.

## What is typed

| Module                           | Typed so far                                          |
| -------------------------------- | ----------------------------------------------------- |
| `sklearn.base`                   | everything                                            |
| `sklearn.callback`               | everything                                            |
| `sklearn.exceptions`             | everything                                            |
| `sklearn.metrics`                | everything                                            |
| `sklearn.metrics.cluster`        | everything                                            |
| `sklearn.metrics.pairwise`       | everything                                            |
| `sklearn.utils`                  | all functions and classes, like `shuffle` and `Bunch` |
| `sklearn.utils.class_weight`     | everything                                            |
| `sklearn.utils.discovery`        | everything                                            |
| `sklearn.utils.extmath`          | everything                                            |
| `sklearn.utils.metadata_routing` | everything                                            |
| `sklearn.utils.validation`       | everything                                            |
| `sklearn`                        | all functions, like `clone` and `set_config`          |

You can still use the rest of scikit-learn, but your type-checker will know less about it. How much it knows depends on
the type-checker.

## How it is tested

- Six type-checkers check the stubs: mypy, basedpyright, basedpython, pyrefly, ty, and zuban.
- [stubtest](https://mypy.readthedocs.io/en/stable/stubtest.html) compares the stubs with the real scikit-learn.
- The [type-tests](tests/README.md) check that the types are right, and that mistakes are reported.

All of this runs on Python 3.12, 3.13, and 3.14.

## Contributing

Contributions are welcome! See [`CONTRIBUTING.md`](CONTRIBUTING.md) to get started.

## Acknowledgements

The project setup is based on that of [scipy-stubs](https://github.com/scipy/scipy-stubs), the official type stubs for SciPy.

## License

[BSD 3-Clause](LICENSE), like scikit-learn.
