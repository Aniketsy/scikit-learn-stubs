# Typing conventions

This page is a part of the [contributing guide](CONTRIBUTING.md).

The same kind of argument is annotated in the same way in all stubs. The types for this
come from three places:

- [optype]: `import optype.numpy as onp` for the array-likes and the arrays.
- [scipy-stubs]: `import scipy.sparse as sp` for the sparse matrices and arrays.
- `sklearn-stubs/_typing.pyi`: what the other two don't have. This private module does
  not exist at runtime. A stub or a type-test can import from it
  (`from sklearn._typing import Int`), but code that is run cannot.

Examples of what each of these types accepts and rejects are in `tests/test_typing.pyi`.

## Data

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
| `array-like of shape (n_samples, n_features)`, with categories | `ToCategory2D`                   |
| `array-like of shape (n_features,)`, with one category each    | `ToCategory1D`                   |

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
- Data that holds categories, like the `X` of a `OneHotEncoder`, can be text, numbers, or
  both. `ToCategory2D` accepts an array of any dtype, a dataframe, and a list or a tuple of
  rows. A row is a sequence that is not a `str`, so one list of text is rejected: it only
  has one dimension. What a row holds is not checked, because mypy infers a `list[object]`
  for a row like `["Male", 1]`. `ToCategory1D` is one such row, or an array, e.g. the
  `drop` of a `OneHotEncoder`. Sparse data is rejected, and an array is not checked for
  the number of its dimensions.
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

## Parameters

scikit-learn validates the parameters of its estimators, and of the functions that are
decorated with `validate_params`, against the constraints that are listed in the source.
The annotation follows the constraint, because that is what scikit-learn accepts:

| Constraint                            | Documented as                       | Annotation              |
| ------------------------------------- | ----------------------------------- | ----------------------- |
| `Integral`, `Interval(Integral, ...)` | `int`                               | `Int`                   |
| `Real`, `Interval(Real, ...)`         | `float`                             | `Float`                 |
| `Interval(RealNotInt, ...)`           | `float`                             | `float`                 |
| `Integral`, `type(np.nan)`            | `int or np.nan`                     | `Int \| float`          |
| `"boolean"`                           | `bool`                              | `Bool`                  |
| `"verbose"`                           | `int` or `bool`                     | `Int \| Bool`           |
| `"random_state"`                      | `int, RandomState instance or None` | `ToRandomState \| None` |
| `StrOptions({"a", "b"})`              | `{"a", "b"}`                        | `Literal["a", "b"]`     |
| `Options(Integral, {0, 1})`           | `{0, 1}`                            | `Literal[0, 1]`         |
| `tuple`                               | `tuple (min, max)`                  | `tuple[Float, Float]`   |

- `Int`, `Float` and `Bool` also accept the scalars of numpy, e.g. the `np.int64` that
  `np.argmax` returns, like the validation of scikit-learn does. A plain `int` would
  reject those.
- `np.nan` is a `float`, and no annotation stands for this one value. So a parameter that
  is documented as `int or np.nan`, like the `unknown_value` of an `OrdinalEncoder`,
  accepts every `float`, and a value like `2.5` is not reported.
- A parameter that is not validated is annotated from its docstring, and from how the
  source uses it, e.g. the `safe: bool` of `clone`.
- Check what happens to a value after it has been validated. For example,
  `ProgressBar(max_propagation_depth=np.int64(1))` passes the validation, but is then
  rejected by a setter that only accepts an `int`. So that parameter is an `int | None`.
- An estimator stores its parameters as they are, so the attribute of a parameter gets
  the same annotation as the parameter.
- A function that gets its other arguments from a `dict` is a
  `Callable[[Any], Any] | Callable[Concatenate[Any, ...], Any]`, like the `func` of a
  `FunctionTransformer`, which is called as `func(X, **kw_args)`. The second member accepts
  a function with more parameters. The first one is there for mypy, which cannot infer the
  type of a lambda from the second one alone. Its attribute is the exception to the rule
  above: it is a plain `Callable[..., Any]`, so that `transformer.func(X, **options)` is
  accepted.
- An argument that is documented as ignored (e.g. `y : Ignored`) is annotated as `Any`,
  so that a subclass can override the method with the type that it needs.
- If an option decides on the result, the function gets an overload for each result, like
  `check_array` for its `accept_sparse`, `dtype` and `ensure_2d`. For a `dtype`, only a
  scalar type of numpy (`np.float32`) or a dtype (`X.dtype`) tells the dtype of the
  result. With a list like `[np.float64, np.float32]` it is `Any`, because the
  type-checkers do not agree on the type of such a list.
- An option that is only known when the code runs gets one more overload, with the union
  of the results, like the `axis` of `normalize` for sparse data. Without it, data of an
  unknown type can get the result of another kind of data.

## Estimators and scoring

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

## Transformers

- A transformer returns an array, or a sparse one if the data are sparse. So `transform` gets
  an overload for `onp.ToFloat2D`, one for `sp.spmatrix`, and one for `sp.sparray`. For a
  `StandardScaler`, the results are an `onp.Array2D`, a `sp.csr_matrix` and a `sp.csr_array`.
  A dataframe becomes an array as well, so `scaler.transform(df).columns` is reported.
- Some transformers keep the CSC format, e.g. the `RobustScaler`: a `csc_matrix` stays a
  `csc_matrix`, and every other format becomes CSR. They get two more overloads, for
  `sp.csc_matrix[Any]` and `sp.csc_array[Any]`. These have to come before the ones for
  `sp.spmatrix` and `sp.sparray`, and need ignore comments, because they overlap with them.
- Some transformers do not accept sparse data, e.g. the `MinMaxScaler`. Their `transform` has
  one signature, for `onp.ToFloat2D`.
- The `LabelEncoder` transforms the labels. Its methods accept a `y`, which is a `ToLabel1D`,
  and no `X`. So its `fit_transform(y)` is not compatible with the one of `TransformerMixin`,
  and needs ignore comments in the stub.
- A `OneHotEncoder` returns sparse data, or an array if its `sparse_output` is false. To tell
  the two apart, the class is generic in the stub: its type parameter is the type of the
  result, and each overload of `__init__` sets it with the annotation of `self`. A plain
  `OneHotEncoder` in an annotation stands for both kinds, because the type variable has the
  default `Any`. It is also `Any` if the flag is a `bool` that is only known at runtime.
- A flag without a type (`Any`) matches every overload, and most type-checkers then take
  the first one. So the first overload of that `__init__` is for `sparse_output: Never`.
  Nothing else matches it, and it gives `Any` as well.
- The sparse result of a `OneHotEncoder` is a CSR matrix, or a CSR array after
  `sklearn.set_config(sparse_interface="sparray")`. A type-checker cannot know this option,
  so the result is the union `sp.csr_matrix[Any] | sp.csr_array[Any]`.
- `PolynomialFeatures` builds new sparse data for sparse data. There the same option decides,
  and not the class of the data: with the default, a `csr_array` gives a `csr_matrix`. It also
  keeps the CSC format. So it has three overloads: one for `onp.ToFloat2D`, one for
  `sp.csc_matrix[Any] | sp.csc_array[Any]`, which gives the same union, and one for the other
  sparse formats, which gives the union of the two CSR classes. In the code of scikit-learn,
  such a result goes through `_align_api_if_sparse`.
- The dtype of these results is `Any`, because they often replace the data. With the exact
  dtype, `X = scaler.fit_transform(X)` would be reported if `X` holds integers.
- A `FunctionTransformer` returns what its `func` returns, and that also depends on the data:
  `np.log1p` gives a dataframe for a dataframe, and an array for a list. So its results are
  `Any`, and the class is not generic.
- `fit_transform` is inherited from `TransformerMixin`, where its result is `Any`. Add it to
  the stub of the transformer, with the same results as `transform`. Its `**fit_params` go to
  `fit`. If `fit` only accepts `X` and `y`, leave them out, so that
  `MinMaxScaler().fit_transform(X, sample_weight=w)` is reported: it raises an error.
- After `set_output(transform="pandas")` the results are dataframes, but the type of the
  transformer does not show this. So `set_output` returns `Any` for `"pandas"` and `"polars"`,
  and `StandardScaler().set_output(transform="pandas").fit_transform(df)` is `Any` too. This
  does not help if `set_output` is called in a line of its own, or if `set_config` sets the
  output of all transformers. If the results are `Any` anyway, as for a `FunctionTransformer`,
  `set_output` returns the transformer for every output.
- What an attribute holds can depend on the parameters. It is annotated with what it holds
  with the default ones, and the rest is left to the [`Any` trick]: the `mean_` of a
  `StandardScaler` can be `None`, and is an `onp.Array1D[np.float64] | Any`.
- The dtype of an attribute can depend on the data. Then it is `Any`: the `scale_` of a
  `MinMaxScaler` is an `onp.Array1D[Any]`.

## Displays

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

## Not decided yet

This is left to the first module that needs it: `cv`.

The arrays of other libraries, which scikit-learn accepts and returns when its
`array_api_dispatch` option is enabled, are not annotated either: the stubs describe what
happens with numpy arrays.

[`Any` trick]: https://typing.python.org/en/latest/guides/writing_stubs.html#the-any-trick
[optype]: https://github.com/jorenham/optype
[scipy-stubs]: https://github.com/scipy/scipy-stubs
