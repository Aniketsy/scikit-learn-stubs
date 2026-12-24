from _typeshed import Incomplete

# NOTE: This stub is only there to keep type-checkers out of this package, which is imported by several modules of
# scikit-learn, e.g. `sklearn.naive_bayes`. It is the only part of scikit-learn that ships stub files of its own
# (`_lib/_compat.pyi` and `_lib/_typing.pyi`), and basedpyright 1.40.2 looks for those in this stub package instead, because
# it is a partial one. It does not find them there, considers them to be deleted, and then forgets where the stubs are. From
# there on, names like `sklearn.utils.Bunch` are reported as an "unknown import symbol".
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
