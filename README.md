# scikit-learn-stubs

Unofficial type hints for [scikit-learn](https://github.com/scikit-learn/scikit-learn).

scikit-learn does not ship with type information. This package adds it, so that your editor and type-checker know what
each function accepts and returns. You don't have to change your code.

> [!WARNING]
> This is a work in progress. Most of scikit-learn is not typed yet, including models like `LogisticRegression`.
> They will be typed here soon 😉

## Example

```python
from sklearn import metrics

y_true = [0, 1, 2, 2]
y_pred = [0, 2, 2, 2]

# What you get: your editor knows the type of each result
score = metrics.f1_score(y_true, y_pred, average="macro")  # float
matrix = metrics.confusion_matrix(y_true, y_pred)  # 2-d array of integers
report = metrics.classification_report(y_true, y_pred)  # str

# How it helps: mistakes are found before you run the code
metrics.f1_score(y_true, y_pred, average="marco")  # error: typo in "macro"
metrics.mean_squared_error(y_true, y_pred, squared=False)  # error: `squared` was removed in 1.6
report["accuracy"]  # error: `report` is a `str`, not a `dict`
```

Without this package, mypy does not know these types, and does not report the three mistakes.

## Installation

You need Python 3.12 or later, and scikit-learn 1.10. Install the package directly from GitHub:

```bash
pip install git+https://github.com/Aniketsy/scikit-learn-stubs.git
```

That's all: there is nothing to import. Run your type-checker as usual.

> [!NOTE]
> This package is not on PyPI yet.

## Progress

So far, 193 of the 582 functions and classes in the
[scikit-learn API reference](https://scikit-learn.org/1.10/api/index.html) are typed:

| Module                    | Typed    | For example                                      |
| ------------------------- | -------- | ------------------------------------------------ |
| `sklearn.metrics`         | all 103  | `accuracy_score`, `roc_curve`, `RocCurveDisplay` |
| `sklearn.base`            | all 16   | `BaseEstimator`, `TransformerMixin`, `clone`     |
| `sklearn.exceptions`      | all 9    | `NotFittedError`, `ConvergenceWarning`           |
| `sklearn.callback`        | all 8    | `ProgressBar`                                    |
| `sklearn`                 | all 4    | `set_config`, `config_context`                   |
| `sklearn.utils`           | 52 of 69 | `check_array`, `shuffle`, `Bunch`                |
| `sklearn.pipeline`        | 1 of 4   | `Pipeline`                                       |
| `sklearn.preprocessing`   | next     | `StandardScaler`, `OneHotEncoder`                |
| `sklearn.model_selection` | next     | `train_test_split`, `GridSearchCV`               |
| `sklearn.linear_model`    | next     | `LogisticRegression`, `Ridge`                    |
| all other modules         | later    | `RandomForestClassifier`, `KMeans`, `PCA`, `SVC` |

You can already use this package if your code needs modules that are not typed yet. They keep working, but your
type-checker knows less about them.

## Questions and answers

### Why should I use this?

You find mistakes before you run your code. This helps most when your code takes long to run: a typo in the last line is
found now, and not after the training. You also look up less in the documentation, because your editor suggests the valid
options while you type.

### Do I have to change my code?

No. You don't have to write type hints in your own code either.

### Does it change how scikit-learn works?

No. Only editors and type-checkers read this package. It is not used when your code runs.

### Does it work in notebooks?

Yes. In VS Code, the [BasedPyright](https://docs.basedpyright.com) extension shows the types in your notebook. To see the
mistakes too, add `"basedpyright.disablePullDiagnostics": true` to your user settings.

You can also check a notebook from the command line with basedpyright, pyrefly, or ty.

## How it is tested

- Six type-checkers check the stubs: mypy, basedpyright, basedpython, pyrefly, ty, and zuban.
- [stubtest](https://mypy.readthedocs.io/en/stable/stubtest.html) compares the stubs with the real scikit-learn.
- The [type-tests](tests/README.md) check that the types are right, and that mistakes are reported.

All of this runs on Python 3.12, 3.13, and 3.14.

## Contributing

Contributions are welcome!

- **Something doesn't work as it should?** Please [open an issue](https://github.com/Aniketsy/scikit-learn-stubs/issues),
  for example if a type is wrong, or if your code is right but you get an error.
- **Want to add or improve stubs?** See [`CONTRIBUTING.md`](CONTRIBUTING.md) to get started.

## Acknowledgements

The project setup is based on that of [scipy-stubs](https://github.com/scipy/scipy-stubs), the official type stubs for SciPy.

## License

[BSD 3-Clause](LICENSE), like scikit-learn.
