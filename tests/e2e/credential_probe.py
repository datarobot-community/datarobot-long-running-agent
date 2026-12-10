"""The credential probe app: the normal app with one test plugin, for ``test_credentials.py``.

Not a shipped plugin: it lives here and is never in ``PLUGINS``. ``credentials.header_providers``
defaults to ``probe``. It adds:

- a ``probe_whoami`` tool that declares ``CredentialSpec("token", "probe")`` and returns a
  fingerprint of the token (never the token); the token "reject" makes it raise
  ``CredentialRejected``;
- a ``probe`` resolver, after the built-ins, that asks the user (``acquire.method: probe``).
  ``ForwardedHeaders`` comes first, so an ``x-datarobot-probe-access-token`` header satisfies it.

    uv run uvicorn tests.e2e.credential_probe:app --port 8095
"""

# No `from __future__ import annotations`: the tool in build_app() is defined with local
# imports, and LangChain resolves its annotations at decoration time.
import hashlib
from typing import Any

HEADER = "x-datarobot-probe-access-token"


def fingerprint(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()[:8]


def build_app():
    import logging
    import os

    from langchain.tools import ToolRuntime
    from langchain_core.tools import tool

    from backend.extensions import load_settings
    from backend.platform.net import patch_httpcore
    from backend.server.context import RunContext
    from backend.server.factory import create_app
    from core.credentials import CredentialNeeded, CredentialRejected, CredentialSpec, requires_credential
    from core.hooks import hookimpl

    # As backend.main does (not imported: it would build a second app).
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    patch_httpcore()

    spec = CredentialSpec("token", "probe")

    @requires_credential(spec)
    @tool
    async def probe_whoami(runtime: ToolRuntime[RunContext]) -> str:
        """Identify the caller to the probe service (needs the user's probe token)."""
        token = (await runtime.context.credential(spec)).token
        if token == "reject":
            raise CredentialRejected(spec)
        return f"probe token fingerprint {fingerprint(token)}"

    class ProbeResolver:
        name = "probe"

        async def resolve(self, spec_, ctx):
            if spec_.provider != "probe":
                return None
            raise CredentialNeeded(
                spec_,
                acquire={"method": "probe", "provider": "probe"},
                message="Connect your probe account (send the x-datarobot-probe-access-token header) to continue.",
            )

    class CredentialProbePlugin:
        name = "credential-probe"

        @hookimpl
        def agent_tools(self):
            return [probe_whoami]

        @hookimpl
        def app_credential_resolvers(self):
            return {"probe": ProbeResolver()}

    plugins = [CredentialProbePlugin()]
    settings = load_settings(plugins)
    if not settings.credentials.header_providers:
        settings = load_settings(plugins, credentials={"header_providers": ["probe"]})
    return create_app(settings, plugins)


def __getattr__(name: str) -> Any:
    # uvicorn's getattr(module, "app"): built on first use, so the client never builds it.
    if name == "app":
        globals()["app"] = build_app()
        return globals()["app"]
    raise AttributeError(name)
