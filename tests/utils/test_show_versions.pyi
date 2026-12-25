from typing import assert_type

from sklearn import show_versions
from sklearn.utils._show_versions import _get_deps_info, _get_sys_info, show_versions as _show_versions

###
# show_versions

assert_type(show_versions(), None)
assert_type(_show_versions(), None)

# it takes no arguments, and it prints the information instead of returning it
show_versions(True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
show_versions()["python"]  # type: ignore[func-returns-value, index]  # pyright: ignore[reportOptionalSubscript]  # pyrefly: ignore[unsupported-operation]

###
# the two helpers that collect what it prints

sys_info = _get_sys_info()
assert_type(sys_info, dict[str, str])
assert_type(sys_info["python"], str)

deps_info = _get_deps_info()
assert_type(deps_info, dict[str, str | None])
assert_type(deps_info["numpy"], str | None)

_get_sys_info(True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
_get_deps_info(True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
# the version of a library that is not installed is `None`
deps_info["pandas"].split(".")  # type: ignore[union-attr]  # pyright: ignore[reportOptionalMemberAccess]  # pyrefly: ignore[missing-attribute]
