# scikit-learn-stubs

**Type stubs for [scikit-learn](https://github.com/scikit-learn/scikit-learn)** (work in progress, unofficial).

> [!WARNING]
> This project has only just started, and almost all of scikit-learn still has to be stubbed.

## Status

|                      |                                                                                                                                                                                                                   |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| scikit-learn         | 1.10                                                                                                                                                                                                              |
| Python               | 3.12, 3.13, and 3.14                                                                                                                                                                                              |
| Tested type-checkers | mypy, basedpyright, basedpython, pyrefly, ty, and zuban                                                                                                                                                           |
| Stubbed so far       | `sklearn.base`, `sklearn.callback`, `sklearn.exceptions`, `sklearn.metrics.cluster`, `sklearn.metrics.pairwise`, `sklearn.utils.metadata_routing`, and parts of `sklearn`, `sklearn.metrics`, and `sklearn.utils` |

The parts of `sklearn`, `sklearn.metrics`, and `sklearn.utils` that have been stubbed so far are:

- `sklearn`: `__version__`, `clone`, `config_context`, `get_config`, `set_config`, and `show_versions`
- `sklearn.metrics`:
  - the classification metrics, which are `accuracy_score`, `f1_score`, `confusion_matrix`, `classification_report`,
    and the 17 other functions of `sklearn.metrics._classification`
  - the clustering metrics, which are `silhouette_score`, `adjusted_rand_score`, `normalized_mutual_info_score`,
    and the 13 other functions that it imports from `sklearn.metrics.cluster`
  - the distance metric objects, which are `DistanceMetric` and the metrics of `sklearn.metrics._dist_metrics` that
    its `get_metric` returns
  - the pairwise metrics, which are `pairwise_distances`, `euclidean_distances`, `pairwise_kernels`, and the 4 other
    functions that it imports from `sklearn.metrics.pairwise`
  - the ranking metrics, which are `roc_auc_score`, `roc_curve`, `precision_recall_curve`, `average_precision_score`,
    and the 10 other functions of `sklearn.metrics._ranking`
  - the regression metrics, which are `r2_score`, `mean_squared_error`, `mean_absolute_error`, and the 14 other
    functions of `sklearn.metrics._regression`
  - the scorers, which are `make_scorer`, `get_scorer`, `get_scorer_names`, `check_scoring`, and the scorer objects of
    `sklearn.metrics._scorer` that these return
- `sklearn.utils`: `Bunch`, `estimator_html_repr`, `get_tags`, `metadata_routing`, and the tags
  (`Tags`, `InputTags`, `TargetTags`, `TransformerTags`, `ClassifierTags`, and `RegressorTags`)

The modules that have not been stubbed yet remain usable: `scikit-learn-stubs` is a
[partial stub package](https://typing.python.org/en/latest/spec/distributing.html#partial-stub-packages),
so type-checkers look in scikit-learn itself for the modules that are missing. How much they find there depends on
the type-checker:

- basedpyright, ty, and zuban infer the types from the scikit-learn sources, and pyrefly uses the scikit-learn stubs
  that it bundles.
- mypy only finds a missing module if the package that it is in has been (partly) stubbed: it finds
  `sklearn.linear_model` and `sklearn.utils.validation`, but not `sklearn.linear_model._logistic`. It treats the
  modules that it does not find as `Any` (so `sklearn.linear_model.LogisticRegression` is `Any` as well), and reports
  an error if one of them is imported directly.

The names that are missing in `sklearn.metrics` and in `sklearn.utils` themselves are treated as `Any` by all
type-checkers, and are not included in a `from sklearn.metrics import *` or a `from sklearn.utils import *`. Likewise,
a `from sklearn import *` does not include the submodules that have not been stubbed yet.

## Installation

`scikit-learn-stubs` has not been released yet. It can be installed from a local clone of this repository:

```bash
pip install .
```

In case you haven't installed `scikit-learn` yet, both can be installed with:

```bash
pip install ".[scikit-learn]"
```

The stubs use [optype](https://github.com/jorenham/optype) for the types of array-likes, and
[scipy-stubs](https://github.com/scipy/scipy-stubs) for those of sparse matrices. Both are installed along with
`scikit-learn-stubs`, so type-checkers will then also use scipy-stubs for the scipy code of your own project.

## Versioning

The version consists of four numbers: `{scikit-learn version}.{stubs version}`.
The first three match the scikit-learn release that the stubs describe, and the fourth is specific to the stubs.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how to set up the development environment and for how the stubs are written and tested.

## Acknowledgements

The project setup is based on that of [scipy-stubs](https://github.com/scipy/scipy-stubs), the official type stubs for SciPy.

## License

`scikit-learn-stubs` is distributed under the [BSD 3-Clause License](LICENSE), like scikit-learn itself.
