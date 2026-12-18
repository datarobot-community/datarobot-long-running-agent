"""HTTP routes: list, connect and disconnect providers, and the provider's redirect back.

The ``PlatformOAuth`` resolver is looked up per request on the app's credential chain (it is
built after plugins are collected). The consent flow calls the OAuth service through ``service``
(``FlowClient``).

``/authorize`` returns the flow's public id and the server's start time; the callback page's
message carries the flow id (and provider) whenever the flow was found, so the browser
finishes only the connect that started it, and ``null`` for a link no flow matches.

The callback URL carries the provider's code and the state: ``CallbackQueryRedactor`` keeps
them out of uvicorn's access log.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from html import escape
from typing import Any, override

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from .connections import DisplayNames, FlowStore, FlowSweep, OAuthConnections, OAuthFlowRejected, OpenService, flow_id

logger = logging.getLogger(__name__)

CALLBACK_PATH = "/api/oauth/callback"
# The browser listens on this BroadcastChannel (and for window messages of this type).
CHANNEL = "agent-oauth"


def public_base_url(request: Request, root_path: str) -> str:
    """The app's public URL. Behind the DataRobot edge the workload prefix is stripped."""
    headers = request.headers
    scheme = headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = headers.get("x-forwarded-host", headers.get("host", request.url.netloc)).split(",")[0].strip()
    prefix = headers.get("x-forwarded-prefix", root_path).rstrip("/")
    return f"{scheme}://{host}{prefix}"


class CallbackQueryRedactor(logging.Filter):
    """Drops the query string (code, state) from uvicorn access-log lines for the callback.
    uvicorn logs ``(client, method, path_with_query, http_version, status)`` as ``args``."""

    @override
    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) >= 3 and isinstance(args[2], str):
            path, sep, _ = args[2].partition("?")
            if sep and path.endswith(CALLBACK_PATH):
                record.args = (*args[:2], f"{path}?[redacted]", *args[3:])
        return True


def redact_callback_in_access_log(logger_name: str = "uvicorn.access") -> None:
    """Install ``CallbackQueryRedactor`` on uvicorn's access logger (once)."""
    access = logging.getLogger(logger_name)
    if not any(isinstance(f, CallbackQueryRedactor) for f in access.filters):
        access.addFilter(CallbackQueryRedactor())


def _callback_page(
    base_url: str, *, provider: str | None, display: str | None, error: str | None, flow: str | None = None
) -> HTMLResponse:
    """Tells the app tab the outcome, then closes the popup (or links back if it was a full tab)."""
    message = {"type": CHANNEL, "provider": provider, "flow": flow, "ok": error is None, "error": error}
    payload = json.dumps(message).replace("<", "\\u003c")
    title = f"{display or provider} connected" if error is None else "Couldn't connect"
    body = "You can close this window." if error is None else escape(error)
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>{escape(title)}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{{font-family:system-ui,sans-serif;margin:3rem auto;max-width:28rem;padding:0 1rem;color:#222}}
@media (prefers-color-scheme:dark){{body{{background:#111;color:#eee}}a{{color:#9cf}}}}</style></head>
<body><h2>{escape(title)}</h2><p>{body}</p><p><a href="{escape(base_url)}/">Back to the app</a></p>
<script>
const msg = {payload};
try {{ new BroadcastChannel({json.dumps(CHANNEL)}).postMessage(msg); }} catch (e) {{}}
try {{ if (window.opener) window.opener.postMessage(msg, window.location.origin); }} catch (e) {{}}
if (msg.ok) setTimeout(() => window.close(), 300);
</script></body></html>"""
    # The page's URL holds the code and state: no Referer carries them to the app's link or favicon.
    return HTMLResponse(html, status_code=200 if error is None else 400, headers={"Referrer-Policy": "no-referrer"})


def build_router(
    store: FlowStore,
    names: DisplayNames,
    *,
    caller: Callable[[], Any],
    service: OpenService,
    root_path: str = "",
    redirect_uri: str | None = None,
    clock: Callable[[], float] = time.time,
) -> APIRouter:
    router = APIRouter(prefix="/api/oauth", tags=["oauth"])
    sweep = FlowSweep()  # per router: OAuthConnections is built per request

    def connections(request: Request) -> OAuthConnections:
        platform = request.app.state.services.runner.credentials.resolver("platform_oauth")
        if platform is None:
            raise HTTPException(503, "OAuth isn't configured")
        return OAuthConnections(platform, store, names, clock, sweep, service=service)

    def known(conns: OAuthConnections, name: str) -> None:
        if name not in conns.providers:
            raise HTTPException(404, f"Unknown provider {name!r}")

    @router.get("/providers")
    async def providers(request: Request) -> dict[str, Any]:
        return {"providers": await connections(request).status(caller().scope)}

    @router.post("/{name}/authorize")
    async def authorize(name: str, request: Request) -> dict[str, Any]:
        conns = connections(request)
        known(conns, name)
        callback = redirect_uri or public_base_url(request, root_path) + CALLBACK_PATH
        logger.info("OAuth authorize %s, callback %s", name, callback)
        started = await conns.start(caller().scope, name, callback)
        return {"redirect_url": started.url, "flow": started.flow, "started_at": started.started_at}

    @router.delete("/{name}")
    async def disconnect(name: str, request: Request) -> dict[str, Any]:
        conns = connections(request)
        known(conns, name)
        return {"disconnected": await conns.disconnect(caller().scope, name)}

    @router.get("/callback", include_in_schema=False)
    async def callback(request: Request) -> HTMLResponse:
        base_url = public_base_url(request, root_path)
        conns = connections(request)
        try:
            name = await conns.finish(caller().scope, request.query_params)
        except OAuthFlowRejected as exc:
            return _callback_page(base_url, provider=exc.provider, display=None, error=str(exc), flow=exc.flow)
        except Exception as exc:  # before the flow was found; the text may carry a response body: type only
            logger.warning("OAuth callback failed: %s", type(exc).__name__)
            return _callback_page(base_url, provider=None, display=None, error="The provider sign-in failed.")
        display = (await names.get(conns.platform)).get(name)
        return _callback_page(
            base_url, provider=name, display=display, error=None, flow=flow_id(request.query_params["state"])
        )

    return router


def no_caller() -> Any:
    """Stands in for ``PluginContext.caller`` when the app gave none (some tests)."""
    raise RuntimeError("The oauth plugin's routes need the app's caller")
