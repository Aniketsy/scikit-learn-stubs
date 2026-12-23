# scikit-learn-stubs

**Type stubs for [scikit-learn](https://github.com/scikit-learn/scikit-learn)** (work in progress, unofficial).

> [!WARNING]
> This project has only just started, and almost all of scikit-learn still has to be stubbed.

## Status

|                      |                                                                     |
| -------------------- | ------------------------------------------------------------------- |
| scikit-learn         | 1.10                                                                |
| Python               | 3.12, 3.13, and 3.14                                                |
| Tested type-checkers | mypy, basedpyright, basedpython, pyrefly, ty, and zuban             |
| Stubbed so far       | `sklearn.__version__`, `get_config`, `set_config`, `config_context` |

The modules that have not been stubbed yet remain usable: `scikit-learn-stubs` is a
[partial stub package](https://typing.python.org/en/latest/spec/distributing.html#partial-stub-packages),
so type-checkers fall back to the scikit-learn sources for everything that is missing.

## Installation

`scikit-learn-stubs` has not been released yet. It can be installed from a local clone of this repository:

```bash
pip install .
```

In case you haven't installed `scikit-learn` yet, both can be installed with:

```bash
pip install ".[scikit-learn]"
```

## Versioning

The version consists of four numbers: `{scikit-learn version}.{stubs version}`.
The first three match the scikit-learn release that the stubs describe, and the fourth is specific to the stubs.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how to set up the development environment and for how the stubs are written and tested.

## Acknowledgements

The project setup is based on that of [scipy-stubs](https://github.com/scipy/scipy-stubs), the official type stubs for SciPy.

## License

`scikit-learn-stubs` is distributed under the [BSD 3-Clause License](LICENSE), like scikit-learn itself.
