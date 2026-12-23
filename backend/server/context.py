"""Per-run context: who the run is for and each tool call's idempotency key, available to every
middleware and tool.

LangGraph hands the agent's ``context_schema`` object to graph code as ``runtime.context``
(tools take a ``runtime: ToolRuntime`` argument, middleware hooks get ``runtime``). The run
function builds one ``RunContext`` per run from the caller, so plugins never read request
globals and the same graph serves every transport (AG-UI, A2A, MCP).

Credentials are fetched lazily through ``RunContext.credential(spec)`` (``token(name)`` is
sugar for a token spec), which runs the app's resolver chain (``backend.platform.credentials``); plugins
contribute resolvers with the ``app_credential_resolvers`` hook.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated

from pydantic import InstanceOf
from pydantic.json_schema import SkipJsonSchema

from ..platform.credentials import Credential, CredentialSpec, CredentialUnavailable, RunCredentials
from ..platform.identity import Caller
from ..platform.memory import short_hash

# Kept for callers of the pre-chain API: also catches CredentialNeeded (a subclass), so a
# tool that catches it to degrade never pauses for the user.
TokenUnavailable = CredentialUnavailable


@dataclass(frozen=True)
class RunContext:
    caller: Caller
    # Public (client-facing) thread id; the graph's thread id is scoped to the caller.
    thread_id: str
    # Not data: LangGraph and ag-ui-langgraph introspect the context schema as JSON Schema.
    # One per run (the per-run credential cache); its repr never shows values.
    # SkipJsonSchema is a class at runtime but an Annotated alias in pydantic's type-checking branch.
    credentials: Annotated[InstanceOf[RunCredentials], SkipJsonSchema()] = field(  # ty: ignore[not-callable]
        default_factory=RunCredentials, repr=False, compare=False
    )
    run_id: str = ""  # stamped on the content records the run writes

    @property
    def user_scope(self) -> str:
        return self.caller.scope

    async def credential(self, spec: CredentialSpec) -> Credential:
        """The caller's credential for ``spec``: raises ``CredentialNeeded`` when the user can
        supply it (the run pauses with ``credential_required``), else ``CredentialUnavailable``."""
        return await self.credentials.get(spec, self)

    async def invalidate(
        self, spec: CredentialSpec, rejected: Credential | None = None, *, repeated: bool = False
    ) -> bool:
        return await self.credentials.invalidate(spec, self, rejected, repeated=repeated)

    async def token(self, name: str) -> str:
        """The caller's token for ``name``; raises ``TokenUnavailable`` when there is none."""
        return (await self.credential(CredentialSpec("token", name))).token

    def idempotency_key(self, tool_call_id: str | None) -> str:
        """The key for one tool call: a hash of the caller's scope, the thread id and the tool call
        id. The checkpoint keeps the tool call id, so every replay of the call gets the same key."""
        if not tool_call_id:
            raise ValueError("An idempotency key needs a tool call id")
        return short_hash(self.user_scope, self.thread_id, tool_call_id)
