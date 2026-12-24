"""Optional forward-only token observation, with no device-to-host reads."""

from contextlib import contextmanager
from contextvars import ContextVar

_observer = ContextVar("supervised_token_observer", default=None)


@contextmanager
def observe_tokens(callback):
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def count_supervised_tokens(kind, labels):
    callback = _observer.get()
    if callback is not None:
        callback(kind, labels.detach().ne(-100).sum())
