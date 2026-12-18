"""The example tools against a fake API: what each sends, and what a 401 or a 403 becomes."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import httpx
import pytest

from backend.platform.credentials import Credential, CredentialRejected, CredentialSpec, credential_spec
from plugins.oauth.tools import box_tools, drive_tools, github_tools


class Ctx:
    async def credential(self, spec: CredentialSpec) -> Credential:
        return Credential({"access_token": f"tok-{spec.provider}"})


def make(factory, handler):
    (tool,) = factory(transport=httpx.MockTransport(handler))
    return tool


async def call(tool, **args):
    return await tool.coroutine(runtime=SimpleNamespace(context=Ctx()), **args)


def google_error(reason: str, message: str) -> dict:
    details = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason}]
    return {"error": {"code": 403, "message": message, "status": "PERMISSION_DENIED", "details": details}}


DRIVE = (
    drive_tools,
    "google",
    "https://www.googleapis.com/drive/v3/files",
    {"q": "trashed=false", "orderBy": "modifiedTime desc", "pageSize": "2", "fields": "files(name)"},
    {"files": [{"name": "plan.doc"}, {"name": "notes.txt"}]},
)
BOX = (
    box_tools,
    "box",
    "https://api.box.com/2.0/folders/0/items",
    {"limit": "2", "fields": "name"},
    {"entries": [{"name": "plan.doc"}, {"name": "notes.txt"}]},
)


@pytest.mark.parametrize(("factory", "provider", "url", "params", "body"), [DRIVE, BOX])
async def test_lists_names_with_the_users_token_and_rejects_on_401(factory, provider, url, params, body):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=body) if len(requests) == 1 else httpx.Response(401, json={})

    tool = make(factory, handler)
    assert credential_spec(tool) == CredentialSpec("token", provider)
    assert await call(tool, count=2) == "plan.doc\nnotes.txt"
    assert str(requests[0].url.copy_with(query=None)) == url and dict(requests[0].url.params) == params
    assert requests[0].headers["authorization"] == f"Bearer tok-{provider}"
    with pytest.raises(CredentialRejected):
        await call(tool)


async def test_drive_missing_scope_asks_again():
    body = google_error("ACCESS_TOKEN_SCOPE_INSUFFICIENT", "Request had insufficient authentication scopes.")
    with pytest.raises(CredentialRejected):
        await call(make(drive_tools, lambda _: httpx.Response(403, json=body)))


DISABLED = "Google Drive API has not been used in project 1 before or it is disabled"
SAML = (
    "Resource protected by organization SAML enforcement. You must grant your OAuth token access to this organization"
)


@pytest.mark.parametrize(
    ("factory", "body", "service", "message"),
    [
        (partial(github_tools, "https://api.github.com"), {"message": f"{SAML}."}, "GitHub", SAML),
        (box_tools, {"type": "error", "message": "Denied by policy."}, "Box", "Denied by policy"),
        (drive_tools, google_error("SERVICE_DISABLED", f"{DISABLED}."), "Google Drive", DISABLED),
    ],
)
async def test_other_403_is_an_error_to_relay(factory, body, service, message):
    result = await call(make(factory, lambda _: httpx.Response(403, json=body)))
    assert result == f"Error: {service} refused access (403): {message}. Reconnecting won't help. Tell the user."


PROXY_PAGE = "<html><body>Access denied by the corporate proxy." + " Contact IT." * 30 + "</body></html>"


@pytest.mark.parametrize("page", [PROXY_PAGE, "{}"], ids=["html", "json-without-message"])
@pytest.mark.parametrize(
    ("factory", "service"),
    [(partial(github_tools, "https://api.github.com"), "GitHub"), (box_tools, "Box"), (drive_tools, "Google Drive")],
)
async def test_a_403_without_the_providers_message_relays_the_page(factory, service, page):
    result = await call(make(factory, lambda _: httpx.Response(403, text=page)))
    assert result == f"Error: {service} refused access (403): {page[:200]}. Reconnecting won't help. Tell the user."
