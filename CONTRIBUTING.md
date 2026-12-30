# Contributing to scikit-learn-stubs

Pull requests are always welcome. When submitting one, please check that:

1. [Tests](#testing), [documentation](#documentation), and [code style](#code-style)
   are in order, and no errors are reported by the type-checkers and stubtest.
   For details, see the [*Local development*](#local-development) section.

   It's also OK to submit work in progress if you're unsure of what this exactly means,
   in which case you'll likely be asked to make some further changes.

1. The contributed code will be **licensed under scikit-learn-stubs' [license]**.
   If you did not write the code yourself, you must ensure the existing license is
   compatible and include the license information in the contributed files, or obtain
   permission from the original author to relicense the contributed code.

## Reporting a problem

Is a type wrong, or does valid code give an error? Please [open an issue][issues] here,
not at scikit-learn. Add a short code example, the error message, and the versions of
your type-checker and scikit-learn.

## Local development

Ensure you have [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
installed. Now you can install the project with the dev dependencies:

```shell
uv sync --exact --python 3.12
```

Installing the lowest supported Python version (3.12 in this example) prevents
your IDE from e.g. auto-importing unsupported `typing` features.

## Just

The common development tasks are defined as [just](https://github.com/casey/just)
recipes in the `justfile` at the root of the repo. It can be installed as a `uv` tool:

```shell
uv tool install rust-just --upgrade
```

To run all checks at once, run:

```shell
just check
```

Running `just` without arguments lists the other, more specific, recipes.

## Lefthook

[Lefthook](https://github.com/evilmartians/lefthook) is a modern Git hooks manager,
which automatically lints and formats your code before you commit it. It will also sync
your `uv` environment with the lockfile when you `git pull` or `git checkout`.

To install it as a `uv` tool, run

```shell
uv tool install lefthook --upgrade
```

To set it up, navigate to the root of the `scikit-learn-stubs` repo, and run

```shell
uvx lefthook install
```

Now let's see if it all works:

```bash
$ uvx lefthook validate
All good
```

See <https://lefthook.dev/> for more information.

## Tox

The linters, type-checkers, and `stubtest` can also be run with
[tox](https://github.com/tox-dev/tox), which checks all supported Python versions.
It can be installed as a `uv` tool:

```shell
uv tool install tox --with tox-uv --upgrade
```

To run all environments (in parallel), run:

```shell
uvx tox p
```

## Writing stubs

The `sklearn-stubs` directory mirrors the `sklearn` package: each runtime module
`sklearn/<path>.py` is described by the stub file `sklearn-stubs/<path>.pyi`.

Most of scikit-learn has not been stubbed yet. To make sure that the stubs can already
be used in the meantime, there are a couple of things to keep in mind:

- **Stub one module at a time, and stub it completely.** A stub that misses some of
  the names of its module will cause false errors for those who use them. To check
  that a single module is completely stubbed and matches the runtime, run e.g.

  ```shell
  just stubtest sklearn._config
  ```

  Without arguments, `just stubtest` validates everything that has been stubbed so
  far, and ignores what is missing.

- **Only import from modules that have been stubbed.** If a stub needs something from a
  module that isn't stubbed yet, then that module should be stubbed first.

- **Mark a package that is not yet complete as such**, by adding a module-level
  `__getattr__` to its `__init__.pyi`, so that the names that are still missing are
  treated as `Any`:

  ```pyi
  from _typeshed import Incomplete

  def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
  ```

  See [incomplete stubs] in the typing documentation for details.

For the modules that have no stubs at all, type-checkers fall back to scikit-learn itself
(how much they find there depends on the type-checker, see the `README.md`).
This requires a [partial stubs marker][partial], which is added to the wheel
from the `wheel-data` directory. It is deliberately kept out of `sklearn-stubs`, because
pyright would otherwise ignore the stubs while checking this project.

## Typing conventions

The same kind of argument is annotated in the same way in all stubs. The types for this
come from three places:

- [optype]: `import optype.numpy as onp` for the array-likes and the arrays.
- [scipy-stubs]: `import scipy.sparse as sp` for the sparse matrices and arrays.
- `sklearn-stubs/_typing.pyi`: what the other two don't have. This private module does
  not exist at runtime. A stub or a type-test can import from it
  (`from sklearn._typing import Int`), but code that is run cannot.

Examples of what each of these types accepts and rejects are in `tests/test_typing.pyi`.

### Data

| Documented as                                                  | Annotation                       |
| -------------------------------------------------------------- | -------------------------------- |
| `array-like of shape (n_samples, n_features)`                  | `onp.ToFloat2D`                  |
| `{array-like, sparse matrix} of shape (n_samples, n_features)` | `onp.ToFloat2D \| Sparse`        |
| `sparse matrix of shape (n_samples, n_features)`               | `Sparse`                         |
| `array-like of shape (n_samples,)`, with numbers               | `onp.ToFloat1D`                  |
| `array-like of shape (n_samples,) or (n_samples, n_outputs)`   | `ToFloat1D2D`                    |
| the same, with class labels                                    | `ToLabel1D2D`                    |
| `array-like of shape (n_samples,)`, with class labels          | `ToLabel1D`                      |
| `1d array-like, or label indicator array`                      | `ToLabel1DOrIndicator`           |
| `1d array-like, or label indicator array / sparse matrix`      | `ToLabel1DOrIndicator \| Sparse` |
| `array-like of str`                                            | `ToStr1D`                        |

- These accept the lists, tuples and arrays of numbers, and the dataframes and series of
  pandas and polars. Use the variants without `Strict` in their name, which do not look
  at the number of dimensions of an array, only at how deep a list is nested.
- Use `ToFloat1D2D` for data with one or two dimensions, and not the union
  `onp.ToFloat1D | onp.ToFloat2D`. With that union, mypy rejects a list of lists whose
  rows hold different kinds of numbers, like `[[0.5, 1.5], [0, 1]]`. For the same reason,
  use `ToLabel1D2D` for the class labels of one or several outputs, and
  `ToLabel1DOrIndicator` for the targets of a classifier that can also be a label
  indicator matrix, and not the union `ToLabel1D | onp.ToFloat2D`.
- They are not the same as `numpy.typing.ArrayLike`, which also holds strings, scalars,
  and arrays of any dtype: a value that is annotated as `ArrayLike` is rejected by them.
  A subclass can also not override a method that is annotated with these types with one
  that uses `ArrayLike`. The methods of the mixins in `sklearn.base` are meant to be
  overridden, so their data is annotated as `Any`.
- Some projects annotate the `y` of their estimators as `ArrayLike`. So the functions that
  they call with this `y` to find out what it holds, like `type_of_target`, do accept an
  `ArrayLike`.
- What is returned is annotated with what scikit-learn returns, e.g.
  `onp.Array1D[np.float64]` or `sp.csr_matrix[np.float64]`, and not with the types above.
  `Sparse` has no attributes at all, not even a `shape`, so nothing could be done with a
  result of that type. If the format of sparse data is not known, leave them to the
  [`Any` trick], as in `onp.Array2D[Any] | Any`.
- A function that finds out whether the data are valid, like `check_array`, accepts
  everything. So its data are annotated as `object`.
- A function that selects samples, like `shuffle`, returns the same kind of data as it
  gets. It accepts data of any type, such as a list of texts, so these are a type variable
  with the bound `Sized`. If it returns several of them in a list, that is a `list[Any]`,
  because a list has one type for all of its items.

### Parameters

scikit-learn validates the parameters of its estimators, and of the functions that are
decorated with `validate_params`, against the constraints that are listed in the source.
The annotation follows the constraint, because that is what scikit-learn accepts:

| Constraint                            | Documented as                       | Annotation              |
| ------------------------------------- | ----------------------------------- | ----------------------- |
| `Integral`, `Interval(Integral, ...)` | `int`                               | `Int`                   |
| `Real`, `Interval(Real, ...)`         | `float`                             | `Float`                 |
| `Interval(RealNotInt, ...)`           | `float`                             | `float`                 |
| `"boolean"`                           | `bool`                              | `Bool`                  |
| `"verbose"`                           | `int` or `bool`                     | `Int \| Bool`           |
| `"random_state"`                      | `int, RandomState instance or None` | `ToRandomState \| None` |
| `StrOptions({"a", "b"})`              | `{"a", "b"}`                        | `Literal["a", "b"]`     |
| `tuple`                               | `tuple (min, max)`                  | `tuple[Float, Float]`   |

- `Int`, `Float` and `Bool` also accept the scalars of numpy, e.g. the `np.int64` that
  `np.argmax` returns, like the validation of scikit-learn does. A plain `int` would
  reject those.
- A parameter that is not validated is annotated from its docstring, and from how the
  source uses it, e.g. the `safe: bool` of `clone`.
- Check what happens to a value after it has been validated. For example,
  `ProgressBar(max_propagation_depth=np.int64(1))` passes the validation, but is then
  rejected by a setter that only accepts an `int`. So that parameter is an `int | None`.
- An estimator stores its parameters as they are, so the attribute of a parameter gets
  the same annotation as the parameter.
- An argument that is documented as ignored (e.g. `y : Ignored`) is annotated as `Any`,
  so that a subclass can override the method with the type that it needs.
- If an option decides on the result, the function gets an overload for each result, like
  `check_array` for its `accept_sparse`, `dtype` and `ensure_2d`. For a `dtype`, only a
  scalar type of numpy (`np.float32`) or a dtype (`X.dtype`) tells the dtype of the
  result. With a list like `[np.float64, np.float32]` it is `Any`, because the
  type-checkers do not agree on the type of such a list.

### Estimators and scoring

| Constraint                            | Documented as                         | Annotation                            |
| ------------------------------------- | ------------------------------------- | ------------------------------------- |
| `HasMethods("fit")`                   | `estimator object implementing 'fit'` | `Estimator`                           |
| `StrOptions(set(get_scorer_names()))` | `str`, the name of a scorer           | `ScorerName`                          |
| `callable`, of a `scoring`            | `callable`, a scorer                  | `ScorerCallable`                      |
| `list`, `tuple`, of a `scoring`       | `list` or `tuple` of names            | `list[str] \| tuple[str, ...]`        |
| `dict`, of a `scoring`                | `dict` of names or scorers            | `Mapping[str, str \| ScorerCallable]` |

- scikit-learn does not require that an estimator inherits from `BaseEstimator`, so
  `Estimator` accepts every object with a `fit` method. It also accepts a value that is
  only known to be a `BaseEstimator`, although that class has no `fit`: this is what mypy
  infers for the items of `[Ridge(), Lasso()]`. The other methods that a function needs,
  like `predict`, are not checked.
- The functions that an estimator calls with itself, like `check_is_fitted(self)` and
  `validate_data(self, X)`, are the exception: there it is an `object`. They are often
  called by a mixin, which has no `fit`.
- Some methods are not always available, e.g. a `Pipeline` only has a `predict` method if its
  last step has one. scikit-learn decorates them with `available_if`. In a stub, they are
  written without this decorator, as if they were always available. A type-checker cannot know
  whether they are, and with the decorator, stubtest would report their `self, /`.
- The name of one scorer is a `Literal`, so that a misspelt name is reported. If the
  constraint is a plain `str`, as for `get_scorer`, the annotation is `str`.
- The names in a list, a tuple or a `dict` are plain `str`. For
  `scoring = ["precision_macro", "recall_macro"]`, a type-checker infers `list[str]`, and
  a list of `ScorerName` would reject that variable. A misspelt name in there is
  therefore not reported.
- Only use the containers that the constraint of the parameter lists: `check_scoring`
  also accepts a `set`, `cross_validate` does not.
- The `dict` is annotated as a `Mapping`, because a `dict[str, str | ScorerCallable]`
  would reject a `dict[str, str]` that is in a variable. A mapping that is not a `dict`
  is rejected by scikit-learn.
- A scorer is called as `scorer(estimator, X, y)`. A metric like `accuracy_score` only
  has two positional parameters, and is rejected as a `scoring`, like scikit-learn does.

### Transformers

- A transformer returns an array, or a sparse one if the data are sparse. So `transform` gets
  an overload for `onp.ToFloat2D`, one for `sp.spmatrix`, and one for `sp.sparray`. For a
  `StandardScaler`, the results are an `onp.Array2D`, a `sp.csr_matrix` and a `sp.csr_array`.
  A dataframe becomes an array as well, so `scaler.transform(df).columns` is reported.
- Some transformers do not accept sparse data, e.g. the `MinMaxScaler`. Their `transform` has
  one signature, for `onp.ToFloat2D`.
- The dtype of these results is `Any`, because they often replace the data. With the exact
  dtype, `X = scaler.fit_transform(X)` would be reported if `X` holds integers.
- `fit_transform` is inherited from `TransformerMixin`, where its result is `Any`. Add it to
  the stub of the transformer, with the same results as `transform`. Its `**fit_params` go to
  `fit`. If `fit` only accepts `X` and `y`, leave them out, so that
  `MinMaxScaler().fit_transform(X, sample_weight=w)` is reported: it raises an error.
- After `set_output(transform="pandas")` the results are dataframes, but the type of the
  transformer does not show this. So `set_output` returns `Any` for `"pandas"` and `"polars"`,
  and `StandardScaler().set_output(transform="pandas").fit_transform(df)` is `Any` too. This
  does not help if `set_output` is called in a line of its own, or if `set_config` sets the
  output of all transformers.
- What an attribute holds can depend on the parameters. It is annotated with what it holds
  with the default ones, and the rest is left to the [`Any` trick]: the `mean_` of a
  `StandardScaler` can be `None`, and is an `onp.Array1D[np.float64] | Any`.
- The dtype of an attribute can depend on the data. Then it is `Any`: the `scale_` of a
  `MinMaxScaler` is an `onp.Array1D[Any]`.

### Displays

The displays plot with matplotlib, which ships its own types. Its classes are imported from
matplotlib itself:

| Documented as                         | Annotation                                  |
| ------------------------------------- | ------------------------------------------- |
| `matplotlib axes, default=None`       | `Axes \| None`                              |
| `matplotlib Figure`                   | `Figure`                                    |
| `matplotlib Artist`                   | the class that is drawn, e.g. `Line2D`      |
| `dict`, with arguments for matplotlib | `Mapping[str, Any]`                         |
| `dict or list of dict`, with the same | `Mapping[str, Any] \| list[dict[str, Any]]` |

- matplotlib is only needed for plotting, so it is not a dependency of the stubs. If it is
  not installed, its classes are `Any`.
- What an attribute holds can depend on how the display was created. It is annotated with
  what it holds after `from_estimator` or `from_predictions`, and the rest is left to the
  [`Any` trick]: the `line_` of a `RocCurveDisplay` is a `Line2D | Any`. It can be used like
  a `Line2D`, a misspelt method is reported, and it can still be compared with `None`.
- The `X` of `from_estimator` is only passed on to the estimator, which can e.g. be a
  pipeline that takes texts. So it is annotated as `Any`.

### Not decided yet

These are left to the first module that needs them: `cv`, and data that is not numeric (e.g.
the input of the encoders).

The arrays of other libraries, which scikit-learn accepts and returns when its
`array_api_dispatch` option is enabled, are not annotated either: the stubs describe what
happens with numpy arrays.

## Testing

See the `README.md` in [`scikit-learn-stubs/tests`][tests].

## Documentation

All documentation lives in the `README.md`. Ensure that the markdown is formatted
correctly with [dprint] by running:

```shell
uv run dprint fmt
```

## Code style

See <https://typing.python.org/en/latest/guides/writing_stubs.html#style-guide>.

## Commit message style

Use [Gitmoji](https://gitmoji.dev/) for commit messages and PR titles, for example:

- ✨ Add stubs for `sklearn.pipeline`
- 🐛 Fix the return type of `roc_curve`
- 📝 Improve the README

For VSCode and VSCodium users, it can be convenient to use the
[`gitmoji-vscode`](https://github.com/seatonjiang/gitmoji-vscode) extension for this.

[`Any` trick]: https://typing.python.org/en/latest/guides/writing_stubs.html#the-any-trick
[dprint]: https://github.com/dprint/dprint
[incomplete stubs]: https://typing.python.org/en/latest/guides/writing_stubs.html#incomplete-stubs
[issues]: https://github.com/Aniketsy/scikit-learn-stubs/issues
[license]: https://github.com/Aniketsy/scikit-learn-stubs/blob/main/LICENSE
[optype]: https://github.com/jorenham/optype
[partial]: https://typing.python.org/en/latest/spec/distributing.html#partial-stub-packages
[scipy-stubs]: https://github.com/scipy/scipy-stubs
[tests]: https://github.com/Aniketsy/scikit-learn-stubs/tree/main/tests
