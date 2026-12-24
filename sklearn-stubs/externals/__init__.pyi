from _typeshed import Incomplete

# The packages that scikit-learn bundles are not part of its API, and are not stubbed.
def __getattr__(name: str) -> Incomplete: ...  # pyright: ignore[reportIncompleteStub]
