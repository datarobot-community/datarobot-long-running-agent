"""``EnvCredentials``: credentials from the process environment.

Covers app-wide secrets and DataRobot credentials the workload injects with
``source: dr-credential`` (one plain-string env var per key, e.g. ``<P>_USER`` /
``<P>_PASSWORD`` for a basic credential, ``<P>_TOKEN`` for bearer/OAuth). Shared service
accounts, not per-user credentials.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping

from core.credentials import Credential, CredentialSpec, ResolveContext


def env_name(*parts: str) -> str:
    return "_".join(re.sub(r"[^A-Za-z0-9]", "_", p).upper() for p in parts)


class EnvCredentials:
    """``token``: ``mapping[provider]`` or ``<PROVIDER>_ACCESS_TOKEN``; other kinds:
    ``<PROVIDER>_<FIELD>`` per field (``mapping["<provider>.<field>"]`` overrides one).
    Every field must be set, else ``None``. Token providers in ``exclude`` are never served
    (``STRICT_IDENTITY``: a shared token must not stand in for a per-user one)."""

    name = "env"

    def __init__(
        self,
        mapping: Mapping[str, str] | None = None,
        environ: Mapping[str, str] | None = None,
        exclude: Iterable[str] = (),
    ) -> None:
        self.mapping: dict[str, str] = dict(mapping or {})
        self.environ = os.environ if environ is None else environ
        self.exclude = frozenset(exclude)

    def _var(self, spec: CredentialSpec, field: str) -> str:
        if spec.kind == "token" and spec.name in self.mapping:
            return self.mapping[spec.name]
        return self.mapping.get(f"{spec.name}.{field}") or env_name(spec.name, field)

    def _values(self, spec: CredentialSpec) -> dict[str, str] | None:
        fields = spec.field_names()
        if not fields or not (spec.provider or spec.target):
            return None
        if spec.kind == "token" and spec.provider in self.exclude:
            return None
        values = {f: self.environ.get(self._var(spec, f)) or "" for f in fields}
        return values if all(values.values()) else None

    def serves(self, spec: CredentialSpec) -> bool:
        """Every variable ``spec`` needs is set (the startup check, ``CredentialChain.check``)."""
        return self._values(spec) is not None

    async def resolve(self, spec: CredentialSpec, ctx: ResolveContext) -> Credential | None:
        values = self._values(spec)
        return None if values is None else Credential(values, source=self.name)
