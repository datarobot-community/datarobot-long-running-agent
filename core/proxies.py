"""The environment's proxies for an httpx client given its own transport.

httpx reads ``HTTP(S)_PROXY``, ``ALL_PROXY`` and ``NO_PROXY`` only for a client built without
``transport=``. ``transports`` mounts the same routes beside the transport, each wrapped like it (a
retry), so such a client routes as a default client would.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
from httpx._utils import get_environment_proxies  # private, no public form: httpx's own proxy and NO_PROXY reading

# ``context.retry_transport``: wraps a transport in one that retries transient errors (``RetryTransport``).
RetryTransportFactory = Callable[..., httpx.AsyncBaseTransport | httpx.BaseTransport]


def transports(
    retry_transport: RetryTransportFactory | None = None,
    *,
    connect_only: bool = False,
    test_transport: Any = None,
    sync: bool = False,
) -> dict[str, Any]:
    """An httpx client's ``transport`` and ``mounts``, each route wrapped by ``retry_transport`` (if set),
    retrying only connect errors with ``connect_only``. ``sync`` is for an ``httpx.Client``. A
    ``test_transport`` is used alone, without proxies."""

    def wrap(transport: Any) -> Any:
        if retry_transport is None:
            return transport
        return retry_transport(transport, connect_only=True) if connect_only else retry_transport(transport)

    if test_transport is not None:
        return {"transport": wrap(test_transport)}
    make = httpx.HTTPTransport if sync else httpx.AsyncHTTPTransport
    mounts: dict[str, Any] = {}
    for pattern, proxy in get_environment_proxies().items():
        mounts[pattern] = None if proxy is None else wrap(make(proxy=proxy))  # None: a NO_PROXY host, no proxy
    return {"transport": wrap(make()), "mounts": mounts}
