"""The credential seam: tools declare what they need (``CredentialSpec``); a configured chain
of resolvers finds it (``EnvCredentials``, ``ForwardedHeaders``, ``StoredTokens``, ``PlatformOAuth``, plus plugin
resolvers); and ``CredentialMiddleware`` asks the user (``credential_required``) when only they
can supply it.

Mechanics: nothing here imports ``backend.*``. The vocabulary (specs, errors, ``Caller``) is
in ``core/credentials.py``. The app's glue is
``RunContext.credential``/``token`` (``backend.server.context``), the ``app_credential_resolvers`` hook
and the settings read by ``backend.server.factory``.
"""

from core.credentials import (
    REASON,
    Credential,
    CredentialError,
    CredentialNeeded,
    CredentialRejected,
    CredentialResolver,
    CredentialSpec,
    CredentialUnavailable,
    ResolveContext,
    interrupt_payload,
    requires_credential,
)

from .chain import CredentialChain, RunCredentials, build_chain
from .defaults import DEFAULT_ORDER, build_default_chain, parse_list, parse_mapping
from .env import EnvCredentials
from .headers import ForwardedHeaders, SignIn
from .middleware import CredentialMiddleware, credential_spec
from .platform_oauth import PlatformOAuth
from .stored import StoredTokens, stored_of

__all__ = [
    "DEFAULT_ORDER",
    "REASON",
    "Credential",
    "CredentialChain",
    "CredentialError",
    "CredentialMiddleware",
    "CredentialNeeded",
    "CredentialRejected",
    "CredentialResolver",
    "CredentialSpec",
    "CredentialUnavailable",
    "EnvCredentials",
    "ForwardedHeaders",
    "PlatformOAuth",
    "ResolveContext",
    "SignIn",
    "RunCredentials",
    "StoredTokens",
    "build_chain",
    "build_default_chain",
    "credential_spec",
    "interrupt_payload",
    "parse_list",
    "parse_mapping",
    "requires_credential",
    "stored_of",
]
