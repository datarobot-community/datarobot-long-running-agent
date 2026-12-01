# Frontend

React + TypeScript + Vite chat UI on [assistant-ui](https://www.assistant-ui.com/) and its AG-UI
adapter, talking to the backend's `/api` (see [Architecture](../docs/concepts/architecture.md)).

## What is vendored, what you edit

Some directories are copied from registries; the rest is yours to edit.

- Vendored: `src/components/ui/`, `src/components/block/` and `src/theme/` come from the dr-ui
  shadcn registry (`@dr-ui` in `components.json`); `src/components/assistant-ui/` started from
  assistant-ui's components, adapted to dr-ui. Some have local edits (e.g.
  `src/theme/theme-provider.tsx`), so diff before re-pulling a registry item: `npx shadcn add`
  overwrites without asking.
- Yours: `src/App.tsx`, `src/plugins.ts` (interrupt renderers and credential acquirers; see
  [Write a plugin](../docs/guides/plugins.md)) and the plugin UIs under `src/plugins/`.

## Commands

From the repo root, `task dev` runs the backend and this dev server together, and `task test`
and `task lint` cover both. In this directory:

```bash
npm ci           # install
npm run dev      # Vite dev server; proxies /api to BACKEND_URL (default http://localhost:8765)
npm run build    # type-check and build to dist/ (the backend serves it with STATIC_DIR)
npm test         # unit tests with Node's own node --test
npm run lint     # oxlint
```
