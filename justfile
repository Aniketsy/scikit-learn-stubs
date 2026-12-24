set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

stubs := "sklearn-stubs"

# list all recipes
_default:
    @just --list

# run all checks: lint, typecheck, typetest, and stubtest
check: lint typecheck typetest stubtest

# ruff, dprint, typos, and zizmor
lint:
    uv run ruff check --show-fixes
    uv run ruff format --check
    uv run dprint check --incremental=false
    uvx typos
    uvx zizmor --quiet --persona=pedantic .

# auto-fix lint and formatting issues
fix:
    uv run ruff check --fix --show-fixes
    uv run ruff format
    uv run dprint fmt

# run all static type-checkers on the stubs
typecheck: ty basedpython zuban pyrefly mypy pyright

ty *paths=stubs:
    uv run ty check --error-on-warning {{ paths }}

basedpython *paths=stubs:
    uv run by check --error-on-warning {{ paths }}

zuban *paths=stubs:
    uv run zuban check {{ paths }}

pyrefly *paths:
    uv run pyrefly check {{ paths }}

# NOTE: like stubtest, mypy is run with the stubs installed non-editable. In an editable install,
# the partial stubs marker from `wheel-data/` is installed without the stubs next to it. That makes
# mypy use the scikit-learn sources for the top-level `sklearn` module, unless it is given all of
# the stubs, so that e.g. `mypy tests` reports false errors.

mypy *paths=".":
    uv run --no-editable --reinstall-package=scikit-learn-stubs mypy {{ paths }}

pyright *paths:
    uv run basedpyright {{ paths }}

# type-check the tests with pyrefly, mypy, and basedpyright
typetest: (pyrefly "tests") (mypy "tests") (pyright "tests")

# NOTE: without arguments, everything that has been stubbed so far is validated. When modules are
# passed instead, the allowlist entries of the other modules are not used, which stubtest would
# otherwise report as an error.

# validate the stubs against the scikit-learn runtime
stubtest *args:
    uv run --no-editable --reinstall-package=scikit-learn-stubs \
        stubtest --allowlist=.mypyignore {{ if args == "" { "--ignore-missing-stub sklearn" } else { "--ignore-unused-allowlist " + args } }}

# run lefthook pre-commit hooks
lefthook *flags="--all-files":
    uvx lefthook run pre-commit {{ flags }}

# remove cache directories and compiled bytecode
clean:
    uvx pyclean . --debris all
