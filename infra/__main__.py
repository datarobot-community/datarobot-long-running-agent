"""What the agent depends on and doesn't own: its use case and memory space, and optional extras.

`dr workload` owns the agent itself (docs/concepts/resources.md). One stack per environment:
`task start` updates the dev stack and `task deploy` the deployed one. The datarobot provider
reads DATAROBOT_ENDPOINT / DATAROBOT_API_TOKEN from the environment. Every entry of `outputs` is
exported: the dev stack's ids are written to ../.env, and `task deploy` puts the deployed stack's in
the environment of `dr workload up`, which reads them through `$NAME` in ../.datarobot.yaml. Names
are env var names (`^[A-Z][A-Z0-9_]*$`, e.g. MY_THING_ID); export ids, never secrets. See README.md.
"""

import os
import shlex
from pathlib import Path
from typing import Any

import contract
import pulumi
import pulumi_datarobot as datarobot
from lib import plugin_enabled
from public_card import public_card_enabled, write_routes
from stack_outputs import write_dotenv

config = pulumi.Config()
stack = pulumi.get_stack()
outputs: dict[str, pulumi.Input[Any]] = {}

# Fail before creating anything on a DataRobot that lacks an API the app needs (contract.toml).
if contract_problems := contract.problems():
    raise pulumi.RunError(contract_problems)


# The app's use case. A local run (no WORKLOAD_ID) reports OTEL traces, metrics and logs to it;
# the deployed workload is linked to it (`useCaseId` in .datarobot.yaml), while its OTEL goes to
# the workload. DATAROBOT_DEFAULT_USE_CASE (from ../.env) reuses an existing one, which Pulumi
# only reads and never deletes; an unknown id fails the update. Otherwise the stack creates one.
# Memory spaces and credentials can't be linked to a use case (no provider field, no use case
# API route), so they stay unlinked.
if default_use_case := os.environ.get("DATAROBOT_DEFAULT_USE_CASE"):
    pulumi.info(f"Using existing use case '{default_use_case}'")
    use_case = datarobot.UseCase.get("use-case-pre-existing", id=default_use_case)

    def _found(args: list[Any]) -> str:
        # The provider only warns ("not found, removing from state") for an unknown id and
        # returns it unchanged; fail instead, so a typo never reaches .env or the workload.
        use_case_id, name = args
        if not name:
            raise ValueError(f"DATAROBOT_DEFAULT_USE_CASE={use_case_id}: no such use case, or no access to it")
        return str(use_case_id)

    use_case_id = pulumi.Output.all(use_case.id, use_case.name).apply(_found)
else:
    use_case = datarobot.UseCase(
        "use-case",
        name=f"Long-running agent [{stack}]",
        description="The long-running agent app: OTEL traces, metrics and logs of its local runs, and its deployed workload",
    )
    use_case_id = use_case.id
outputs["DATAROBOT_USE_CASE_ID"] = use_case_id

# The memory space the app keeps threads, checkpoints and app data in. The app requires
# MEMORY_SPACE_ID and never creates a space itself. `pulumi destroy` deletes it with its data.
space = datarobot.MemorySpace(
    "memory",
    description=f"agent app memory ({stack})",
)
outputs["MEMORY_SPACE_ID"] = space.id

# The mem0 plugin's long-term memory, only when PLUGINS in ../.env lists mem0: a dedicated space, never the chat space (see
# plugins/mem0/README.md). Its extraction model is a per-space setting
# fixed at creation, so it is set here; keep the default in step with DEFAULT_LLM_MODEL in
# plugins/mem0/__init__.py (infra can't import the app). MEM0_SPACE_ID wins over MEM0_SPACE_KEY.
if plugin_enabled("mem0"):
    mem0_space = datarobot.MemorySpace(
        "mem0-memory",
        description=f"agent app mem0 long-term memory ({stack})",
        llm_model_name=config.get("mem0LlmModel")
        or os.environ.get("MEM0_LLM_MODEL")
        or "anthropic/claude-haiku-4-5-20251001",
    )
    outputs["MEM0_SPACE_ID"] = mem0_space.id
else:
    # Exported empty, so `task deploy` replaces any id ../.env still holds (empty counts as unset).
    outputs["MEM0_SPACE_ID"] = ""

# The oauth plugin's providers: one per <P>_CLIENT_ID and _SECRET pair in ../.env.
if plugin_enabled("oauth"):
    providers: dict[str, Any] = {}
    for provider, label in (("box", "Box"), ("github", "GitHub"), ("google", "Google")):
        client_id = os.environ.get(f"{provider.upper()}_CLIENT_ID")
        client_secret = os.environ.get(f"{provider.upper()}_CLIENT_SECRET")
        if client_id and client_secret:
            oauth_app = datarobot.AppOauth(
                f"oauth-{provider}",
                name=f"agent-{stack}-{provider}",
                type=provider,
                client_id=client_id,
                client_secret=client_secret,
            )
            providers[provider] = {"id": oauth_app.id, "display_name": label}
    # "" reads as unset, so with no provider the app stops at startup and says what to do.
    outputs["OAUTH_PROVIDERS"] = pulumi.Output.json_dumps(providers) if providers else ""
else:
    # Exported empty, so `task deploy` replaces any value ../.env still holds.
    outputs["OAUTH_PROVIDERS"] = ""

# Example credential: an API token stored as a DataRobot credential, for a tool or plugin
# that reads one (set with `pulumi config set --secret apiToken ...`). Skipped when unset.
api_token = config.get_secret("apiToken")
if api_token is not None:
    credential = datarobot.ApiTokenCredential(
        "api-token",
        name=f"agent-{stack}-api-token",
        description="Example credential for the agent app workload",
        api_token=api_token,
    )
    outputs["API_TOKEN_CREDENTIAL_ID"] = credential.id

# SESSION_SECRET_KEY (from ../.env, generated by `dr dotenv setup`) reaches the workload as a
# DataRobot credential: SESSION_SECRET_KEY_CREDENTIAL is a `dr-credential:<id>/apiToken` reference,
# which `dr workload up` resolves, so the secret never reaches the workload spec. A name of its own,
# so a missing export can never send the key from ../.env instead. Empty when SESSION_SECRET_KEY is.
if session_secret_key := os.environ.get("SESSION_SECRET_KEY"):
    session_credential = datarobot.ApiTokenCredential(
        "session-secret-key",
        name=f"agent-{stack}-session-secret-key",
        description="SESSION_SECRET_KEY of the agent app workload",
        api_token=pulumi.Output.secret(session_secret_key),
        # A new key replaces the credential, and its name is fixed: delete the old one first.
        opts=pulumi.ResourceOptions(delete_before_replace=True),
    )
    outputs["SESSION_SECRET_KEY_CREDENTIAL"] = session_credential.id.apply(lambda cid: f"dr-credential:{cid}/apiToken")
else:
    outputs["SESSION_SECRET_KEY_CREDENTIAL"] = ""


for name, value in outputs.items():
    pulumi.export(name, value)

# INFRA_OUTPUTS, set by `task infra:apply`, picks the file: the dev stack's ids go to ../.env for
# local runs. The deployed stack writes only ../.deploy.env; `task deploy` reads its outputs with
# `pulumi stack output`. Unset (a `pulumi up` by hand) writes nothing.
match os.environ.get("INFRA_OUTPUTS"):
    case "dotenv":
        # Only the ids: SESSION_SECRET_KEY_CREDENTIAL is for the workload.
        dotenv_names = ("DATAROBOT_USE_CASE_ID", "MEMORY_SPACE_ID", "MEM0_SPACE_ID", "OAUTH_PROVIDERS")
        dotenv = {name: outputs[name] for name in dotenv_names if name in outputs}
        if "OAUTH_PROVIDERS" in dotenv:
            # Shell-quoted: `task start` reads .env with `set -a; . ./.env`, which breaks on bare JSON.
            dotenv["OAUTH_PROVIDERS"] = pulumi.Output.from_input(dotenv["OAUTH_PROVIDERS"]).apply(shlex.quote)
        write_dotenv("../.env", dotenv)
    case "deploy":
        # The agent card's routes (docs/guides/deployment.md#optional-a-public-agent-card).
        if not pulumi.runtime.is_dry_run():
            public = public_card_enabled(Path("../workflow.yaml"))
            if write_routes(Path("../.datarobot.yaml"), public):
                pulumi.log.info(f"updated ../.datarobot.yaml: agent card routes {'added' if public else 'removed'}")
        # The image build's settings (docs/concepts/resources.md#build-settings). PLUGINS is always
        # written, empty when unset, so the file exists for the build to require.
        write_dotenv("../.deploy.env", {"PLUGINS": os.environ.get("PLUGINS", "")})
