"""The default chain from plain settings: ``env``, ``headers``, ``stored``, ``platform_oauth``,
``signin``, plus
resolvers plugins contribute. Mechanics; the app's factory calls ``build_default_chain`` once."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from core.config import parse_list, parse_mapping
from core.credentials import DEFAULT_CACHE_SECONDS, CredentialResolver
from core.storage import DocStore

from .chain import CredentialChain, build_chain
from .env import EnvCredentials
from .headers import ForwardedHeaders, SignIn
from .platform_oauth import PlatformOAuth, oauth_component
from .stored import StoredTokens

DEFAULT_ORDER = ("env", "headers", "stored", "platform_oauth", "signin")
# The DataRobot token is always the user's own (a per-user source may serve it).
DATAROBOT_PROVIDER = "datarobot"


def build_default_chain(
    order: str | Sequence[str] = DEFAULT_ORDER,
    *,
    header_providers: str | Sequence[str] = "",
    external_provider: str | None = "external",
    oauth_providers: str | Mapping[str, str] = "",
    strict: bool = False,
    datarobot_endpoint: str | None = None,
    datarobot_api_token: str | None = None,
    store: DocStore | None = None,
    session_secret_key: str = "",
    session_secret_key_previous: str = "",
    cache_seconds: float = DEFAULT_CACHE_SECONDS,
    extra: Mapping[str, CredentialResolver] | None = None,
    oauth_factory: Callable[[list[str], str, str], Any] = oauth_component,
) -> CredentialChain:
    """PlatformOAuth is built (and ``datarobot.auth`` imported) only when ``oauth_providers``
    names at least one provider. ``strict`` (``STRICT_IDENTITY``): ``env`` serves no token for
    a provider with a per-user source (OAuth, header or external providers, ``datarobot``)."""
    providers = parse_mapping(oauth_providers)
    per_user = {
        *providers,
        *parse_list(header_providers),
        *([external_provider] if external_provider else []),
        DATAROBOT_PROVIDER,
    }
    platform = None
    if providers:
        if store is None or not datarobot_endpoint or not datarobot_api_token:
            raise ValueError("PlatformOAuth needs the app store and the DataRobot endpoint and token")
        component = oauth_factory(list(providers.values()), datarobot_endpoint, datarobot_api_token)
        platform = PlatformOAuth(component, providers, store, max_age=cache_seconds)
    headers = ForwardedHeaders(external_provider or None, parse_list(header_providers))
    builtins: dict[str, CredentialResolver | None] = {
        "env": EnvCredentials(exclude=per_user if strict else ()),
        "headers": headers,
        "stored": (
            StoredTokens.from_secret(store, headers, session_secret_key, session_secret_key_previous)
            if store is not None
            else None
        ),
        "platform_oauth": platform,
        "signin": SignIn(external_provider or None),
    }
    return build_chain(parse_list(order), builtins, extra, max_age=cache_seconds)
