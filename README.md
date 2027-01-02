# scikit-learn-stubs

Unofficial type hints for [scikit-learn](https://github.com/scikit-learn/scikit-learn).

scikit-learn does not ship with type information. This package adds it, so that your editor and type-checker know what
each function accepts and returns. You don't have to change your code.

> [!WARNING]
> This is a work in progress. Most of scikit-learn is not typed yet, including models like `LogisticRegression`.
> They will be typed here soon 😉

## Example

Your editor shows the type of each result, and finds mistakes before you run the code. Here, VS Code finds a wrong
option, a renamed parameter, and a wrong return type:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/vscode-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/vscode-light.png">
  <img alt="VS Code shows the type of each result of the sklearn.metrics functions, and marks three mistakes" src="assets/vscode-light.png" width="595">
</picture>

It works in notebooks too. Here, JupyterLab finds a wrong value of `normalize` before the cell runs:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/jupyterlab-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/jupyterlab-light.png">
  <img alt="JupyterLab marks normalize=True in a call of ConfusionMatrixDisplay.from_predictions" src="assets/jupyterlab-light.png" width="660">
</picture>

Both pictures use [basedpyright](https://docs.basedpyright.com). JupyterLab also needs
[jupyterlab-lsp](https://github.com/jupyter-lsp/jupyterlab-lsp). Without this package, basedpyright finds none of these
four mistakes.

## Installation

You need Python 3.12 or later, and scikit-learn 1.10. Install the package directly from GitHub:

```bash
pip install git+https://github.com/Aniketsy/scikit-learn-stubs.git
```

That's all: there is nothing to import. Run your type-checker as usual.

> [!NOTE]
> This package is not on PyPI yet.

## Progress

So far, 224 of the 582 functions and classes in the
[scikit-learn API reference](https://scikit-learn.org/1.10/api/index.html) are typed:

| Module                    | Typed    | For example                                      |
| ------------------------- | -------- | ------------------------------------------------ |
| `sklearn.metrics`         | all 103  | `accuracy_score`, `roc_curve`, `RocCurveDisplay` |
| `sklearn.base`            | all 16   | `BaseEstimator`, `TransformerMixin`, `clone`     |
| `sklearn.exceptions`      | all 9    | `NotFittedError`, `ConvergenceWarning`           |
| `sklearn.callback`        | all 8    | `ProgressBar`                                    |
| `sklearn`                 | all 4    | `set_config`, `config_context`                   |
| `sklearn.utils`           | all 69   | `check_array`, `shuffle`, `Bunch`                |
| `sklearn.pipeline`        | all 4    | `Pipeline`, `make_pipeline`, `FeatureUnion`      |
| `sklearn.preprocessing`   | 11 of 29 | `StandardScaler`, `OneHotEncoder`                |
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
