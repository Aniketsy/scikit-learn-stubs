from multiprocessing.connection import Listener
from typing import Any, Literal, assert_type

from sklearn.callback._transport import _TRANSPORT_THREAD_NAME_PREFIX, Channel, _listeners, close_listener, open_listener

def _consume(message: dict[str, Any]) -> None: ...

channel: Channel
record: list[object]

###
# Channel

assert_type(Channel(_consume), Channel)
assert_type(Channel(message_consumer=record.append), Channel)
assert_type(channel.send({"event": "begin", "path": [0]}), None)
assert_type(channel.send(None), None)
assert_type(channel.disconnect(), None)
assert_type(channel.close(), None)
assert_type(channel.is_reusable(), bool)

Channel()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
Channel(record)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
channel.send()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]

# only what is needed to connect to the listener is pickled
state = channel.__getstate__()
assert_type(state, dict[str, Any])
assert_type(channel.__setstate__(state), None)

###
# the listeners

address, authkey = open_listener(_consume)
assert_type(address, str)
assert_type(authkey, bytes)
assert_type(open_listener(record.append), tuple[str, bytes])
assert_type(close_listener(address), None)
assert_type(_listeners, dict[str, Listener])
assert_type(_listeners[address], Listener)
assert_type(_TRANSPORT_THREAD_NAME_PREFIX, Literal["sklearn_callback_transport_"])

open_listener()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]  # pyrefly: ignore[missing-argument]
open_listener(record)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
close_listener(authkey)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
