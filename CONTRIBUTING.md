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

The same kind of argument is annotated in the same way in all stubs. The rules for this
are in [`TYPING_CONVENTIONS.md`](TYPING_CONVENTIONS.md): which type to use for data,
parameters, estimators, scorers, transformers and displays.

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

[dprint]: https://github.com/dprint/dprint
[incomplete stubs]: https://typing.python.org/en/latest/guides/writing_stubs.html#incomplete-stubs
[issues]: https://github.com/Aniketsy/scikit-learn-stubs/issues
[license]: https://github.com/Aniketsy/scikit-learn-stubs/blob/main/LICENSE
[partial]: https://typing.python.org/en/latest/spec/distributing.html#partial-stub-packages
[tests]: https://github.com/Aniketsy/scikit-learn-stubs/tree/main/tests
