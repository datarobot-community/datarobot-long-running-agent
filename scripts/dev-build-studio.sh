#!/usr/bin/env bash
# Build Studio (`dr build-studio`, the xp dashboard) for `task dev`, on the dev use case.
# Run from the repo root with .env loaded: Analyze trace runs .venv/bin/tensile from here.
# It never fails `task dev`: if Build Studio can't start, it says why and exits 0, so the
# backend and the frontend keep running.
#
#   DEV_BUILD_STUDIO=false   don't start it
#   BUILD_STUDIO_PORT        its port (default 8090)
#   DATAROBOT_USE_CASE_ID    the entity it watches (written to .env by `task infra:up:dev`)
set -u

case "$(printf '%s' "${DEV_BUILD_STUDIO:-true}" | tr '[:upper:]' '[:lower:]')" in
  false | 0 | no | off)
    echo "dev:build-studio: off (DEV_BUILD_STUDIO=${DEV_BUILD_STUDIO})."
    exit 0
    ;;
esac

if ! command -v dr >/dev/null 2>&1; then
  echo "dev:build-studio: skipped: the dr CLI is not on PATH."
  exit 0
fi
# An older dr answers `build-studio --help` with its root help, and exits 0.
if ! dr --skip-plugin-update-check build-studio --help 2>/dev/null | grep -q 'dr build-studio'; then
  echo "dev:build-studio: skipped: Build Studio needs dr 0.19.0 or later (\`dr self version\`; \`dr self update\`)."
  exit 0
fi

# --skip-plugin-update-check keeps dr from prompting (nothing can answer here), so an xp
# installed earlier is never moved forward. Analyze trace is on by default from xp 2.5.0
# (Assist from 2.3.0); older ones start without it.
version_lt() { # version_lt A B: A < B, numerically by dotted part
  awk -v a="$1" -v b="$2" 'BEGIN {
    n = split(a, x, "."); m = split(b, y, "."); if (m > n) n = m
    for (i = 1; i <= n; i++) { if (x[i] + 0 < y[i] + 0) exit 0; if (x[i] + 0 > y[i] + 0) exit 1 }
    exit 1 }'
}
xp_version="$(dr --skip-plugin-update-check plugin version xp 2>/dev/null | tr -d '[:space:]')"
if [ -n "$xp_version" ] && version_lt "$xp_version" 2.5.0; then
  echo "dev:build-studio: WARNING: the xp plugin is ${xp_version}; Analyze trace needs 2.5.0 or later. Run \`dr plugin update xp\`, then restart \`task dev\`."
fi

entity=()
if [ -n "${DATAROBOT_USE_CASE_ID:-}" ]; then
  entity=(--entity-type use_case --entity-id "$DATAROBOT_USE_CASE_ID")
else
  echo "dev:build-studio: no DATAROBOT_USE_CASE_ID in .env (run \`task infra:up:dev\`); pick an entity in Build Studio."
fi

port="${BUILD_STUDIO_PORT:-8090}"
echo "dev:build-studio: Build Studio on http://localhost:${port}"
# --yes: install the xp and opencode plugins if they're missing (nothing can answer a prompt here).
dr --skip-plugin-update-check build-studio --yes ${entity[@]+"${entity[@]}"} --port "$port" --plain-output
status=$?
if [ "$status" -ne 0 ]; then
  echo "dev:build-studio: Build Studio exited with status ${status} (port ${port} in use? \`dr auth check\`?); the app keeps running."
fi
exit 0
