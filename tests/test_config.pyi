from contextlib import _GeneratorContextManager
from typing import Literal, assert_type

import sklearn
from sklearn import config_context, get_config, set_config

###

assert_type(sklearn.__version__, str)

# get_config
assert_type(get_config()["assume_finite"], bool)
assert_type(get_config()["working_memory"], int)
assert_type(get_config()["display"], Literal["text", "diagram"])
assert_type(get_config()["transform_output"], Literal["default", "pandas", "polars"])
assert_type(get_config()["sparse_interface"], Literal["sparray", "spmatrix"])

get_config()["does_not_exist"]  # type: ignore[typeddict-item]  # pyright: ignore[reportGeneralTypeIssues]  # pyrefly: ignore[bad-typed-dict-key]

# set_config
assert_type(set_config(), None)
assert_type(set_config(assume_finite=True), None)
assert_type(set_config(working_memory=512, display="text"), None)
assert_type(set_config(transform_output="pandas", sparse_interface="sparray"), None)
assert_type(set_config(**get_config()), None)

set_config(display="html")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
set_config(working_memory="512")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]

# config_context
assert_type(config_context(), _GeneratorContextManager[None])
assert_type(config_context(assume_finite=True, display="text"), _GeneratorContextManager[None])

with config_context(transform_output="polars") as ctx:
    assert_type(ctx, None)

config_context(True)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[bad-argument-count]
config_context(display="html")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
