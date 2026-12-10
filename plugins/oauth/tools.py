"""Example OAuth tool: the user's recently updated GitHub repositories.

Contributed only when a ``github`` provider is configured and ``OAUTH_EXAMPLE_TOOLS=true``
(plugin tools join every profile, so the demo tool is opt-in). It shows the pattern: declare
the credential, read it from the run context, raise ``CredentialRejected`` on a 401, retry
transient errors with ``context.retry_transport``.
"""

# No `from __future__ import annotations`: LangChain resolves the tool's annotations at
# decoration time, inside github_tools().

import httpx
from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool

from core.credentials import CredentialRejected, CredentialSpec, RunContext, requires_credential
from core.proxies import RetryTransportFactory, transports

GITHUB = CredentialSpec("token", "github")


def github_tools(
    api_url: str,
    transport: httpx.AsyncBaseTransport | None = None,
    retry_transport: RetryTransportFactory | None = None,
) -> list[BaseTool]:
    api_url = api_url.rstrip("/")

    @requires_credential(GITHUB)
    @tool
    async def list_github_repos(runtime: ToolRuntime[RunContext], count: int = 5) -> str:
        """List the user's most recently updated GitHub repositories (full names)."""
        token = (await runtime.context.credential(GITHUB)).token
        async with httpx.AsyncClient(**transports(retry_transport, test_transport=transport), timeout=10) as client:
            response = await client.get(
                f"{api_url}/user/repos",
                params={"sort": "updated", "per_page": max(1, min(count, 50))},
                headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            )
        if response.status_code == 401:
            raise CredentialRejected(GITHUB)
        response.raise_for_status()
        names: list[str] = [repo["full_name"] for repo in response.json()]
        return "\n".join(names) or "No repositories."

    return [list_github_repos]
