"""Example OAuth tools: the user's recent GitHub repositories, Google Drive files and Box files.

Each is contributed only when its provider (``github``, ``google``, ``box``) is configured and
``oauth.example_tools`` is on. They show the pattern: declare the credential, read it from the run
context, raise ``CredentialRejected`` on a 401, return any other 403 as an error the model relays,
retry transient errors with ``context.retry_transport``.
"""

# No `from __future__ import annotations`: LangChain resolves the tool's annotations at
# decoration time, inside each factory.

import httpx
from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool

from core.credentials import CredentialRejected, CredentialSpec, RunContext, requires_credential
from core.proxies import RetryTransportFactory, transports

GITHUB = CredentialSpec("token", "github")
GOOGLE = CredentialSpec("token", "google")
BOX = CredentialSpec("token", "box")


def _refused(service: str, response: httpx.Response, *path: str) -> str:
    """A 403 as an error the model relays: the provider's message at ``path`` in the JSON body, else
    the body's start (a proxy's or firewall's page)."""
    try:
        message = response.json()
        for key in path:
            message = message[key]
    except ValueError, KeyError, TypeError:
        message = response.text[:200]
    return f"Error: {service} refused access (403): {message.rstrip('.')}. Reconnecting won't help. Tell the user."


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
        if response.status_code == 403:
            return _refused("GitHub", response, "message")
        response.raise_for_status()
        names: list[str] = [repo["full_name"] for repo in response.json()]
        return "\n".join(names) or "No repositories."

    return [list_github_repos]


def drive_tools(
    transport: httpx.AsyncBaseTransport | None = None,
    retry_transport: RetryTransportFactory | None = None,
) -> list[BaseTool]:
    @requires_credential(GOOGLE)
    @tool
    async def list_drive_files(runtime: ToolRuntime[RunContext], count: int = 5) -> str:
        """List the user's most recently modified Google Drive files (names)."""
        token = (await runtime.context.credential(GOOGLE)).token
        async with httpx.AsyncClient(**transports(retry_transport, test_transport=transport), timeout=10) as client:
            response = await client.get(
                "https://www.googleapis.com/drive/v3/files",
                params={
                    "q": "trashed=false",
                    "orderBy": "modifiedTime desc",
                    "pageSize": max(1, min(count, 50)),
                    "fields": "files(name)",
                },
                headers={"Authorization": f"Bearer {token}"},
            )
        # A grant missing the Drive scope can be fixed by consenting again.
        if response.status_code == 401 or (
            response.status_code == 403 and "ACCESS_TOKEN_SCOPE_INSUFFICIENT" in response.text
        ):
            raise CredentialRejected(GOOGLE)
        if response.status_code == 403:
            return _refused("Google Drive", response, "error", "message")
        response.raise_for_status()
        names: list[str] = [file["name"] for file in response.json()["files"]]
        return "\n".join(names) or "No files."

    return [list_drive_files]


def box_tools(
    transport: httpx.AsyncBaseTransport | None = None,
    retry_transport: RetryTransportFactory | None = None,
) -> list[BaseTool]:
    @requires_credential(BOX)
    @tool
    async def list_box_files(runtime: ToolRuntime[RunContext], count: int = 5) -> str:
        """List the files and folders in the user's Box root folder (names)."""
        token = (await runtime.context.credential(BOX)).token
        async with httpx.AsyncClient(**transports(retry_transport, test_transport=transport), timeout=10) as client:
            response = await client.get(
                "https://api.box.com/2.0/folders/0/items",
                params={"limit": max(1, min(count, 50)), "fields": "name"},
                headers={"Authorization": f"Bearer {token}"},
            )
        if response.status_code == 401:
            raise CredentialRejected(BOX)
        if response.status_code == 403:
            return _refused("Box", response, "message")
        response.raise_for_status()
        names: list[str] = [item["name"] for item in response.json()["entries"]]
        return "\n".join(names) or "No files."

    return [list_box_files]
