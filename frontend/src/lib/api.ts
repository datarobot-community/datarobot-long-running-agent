// Backend API. Every URL is prefixed with the workload base path the server injects into
// index.html, because the DataRobot edge strips that prefix before forwarding requests.
// Never send an Authorization header: the edge would treat it as a DataRobot API key.

import type { CommandsConfig } from "./commands";

declare global {
  interface Window {
    __APP_CONFIG__?: {
      name?: string | null;
      basePath?: string;
      plugins?: Record<string, unknown>;
      commands?: CommandsConfig;
    };
  }
}

export const BASE_PATH = window.__APP_CONFIG__?.basePath ?? "";

/** Values a backend plugin exposes to the browser (its `client_config()`), if it is enabled. */
export function pluginConfig<T = Record<string, unknown>>(name: string): T | undefined {
  return window.__APP_CONFIG__?.plugins?.[name] as T | undefined;
}
/** Skill commands and which built-ins are on (`backend/server/commands.py`). */
export const COMMANDS_CONFIG: CommandsConfig | undefined = window.__APP_CONFIG__?.commands;
export const AGENT_URL = `${BASE_PATH}/generate/stream`;

export type ThreadSummary = {
  thread_id: string;
  title: string;
  updated_at: string;
  pending_interrupt: boolean;
};

export type AgUiInterrupt = {
  id: string;
  reason: string;
  message?: string;
  toolCallId?: string;
  responseSchema?: Record<string, unknown>;
  metadata?: Record<string, unknown>;
};

export type ThreadHistory = {
  messages: unknown[];
  interrupt: AgUiInterrupt[] | null;
  state: Record<string, unknown> | null;
};

export type Theme = "light" | "dark";
/** Per-user settings (GET/PATCH /api/settings); null means "not chosen, use the default". */
export type UserSettings = { theme: Theme | null };

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE_PATH}${path}`, {
    ...init,
    credentials: "same-origin",
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!response.ok) {
    const error = new Error(`${init?.method ?? "GET"} ${path} failed: ${response.status}`);
    throw Object.assign(error, { status: response.status });
  }
  return response.json() as Promise<T>;
}

export const api = {
  listThreads: () => request<{ threads: ThreadSummary[] }>("/api/threads").then((r) => r.threads),
  createThread: (thread_id: string) =>
    request("/api/threads", { method: "POST", body: JSON.stringify({ thread_id }) }),
  history: (threadId: string) => request<ThreadHistory>(`/api/threads/${threadId}/messages`),
  /** The thread's run record (docs/concepts/runs.md). */
  run: (threadId: string) => request<{ status: string }>(`/api/threads/${threadId}/run`),
  rename: (threadId: string, title: string) =>
    request(`/api/threads/${threadId}`, { method: "PATCH", body: JSON.stringify({ title }) }),
  remove: (threadId: string) => request(`/api/threads/${threadId}`, { method: "DELETE" }),
  /** Stop the thread's live run, or the run `runId` names. Closing the stream only detaches from it. */
  cancelRun: (threadId: string, runId?: string) =>
    request(`/api/threads/${threadId}/run/cancel`, { method: "POST", body: JSON.stringify({ run_id: runId }) }),
  getSettings: () => request<UserSettings>("/api/settings"),
  /** RFC 7386 merge patch: null resets a key to its default. */
  patchSettings: (changes: Partial<UserSettings>) =>
    request<UserSettings>("/api/settings", { method: "PATCH", body: JSON.stringify(changes) }),
  whoami: () => request<{ user: string; source_header: string | null }>("/api/whoami"),
};
