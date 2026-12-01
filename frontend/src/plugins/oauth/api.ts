// The OAuth plugin's routes (plugins/oauth/routes.py). Same rules as lib/api.ts:
// prefix BASE_PATH, send the session cookie, never an Authorization header.
import { BASE_PATH } from "@/lib/api";

export type OAuthProviderStatus = {
  name: string;
  display_name: string;
  connected: boolean;
  account: string | null;
  connected_at: string | null;
};

async function call<T>(method: string, path: string): Promise<T> {
  const response = await fetch(`${BASE_PATH}/api/oauth${path}`, { method, credentials: "same-origin" });
  if (!response.ok) throw new Error(`${method} /api/oauth${path} failed: ${response.status}`);
  return response.json() as Promise<T>;
}

export const oauthApi = {
  providers: () => call<{ providers: OAuthProviderStatus[] }>("GET", "/providers").then((r) => r.providers),
  /** Starts consent: the popup's URL, the flow's id (echoed by its callback page) and the server's start time. */
  authorize: (name: string) =>
    call<{ redirect_url: string; flow: string; started_at: string }>("POST", `/${encodeURIComponent(name)}/authorize`),
  disconnect: (name: string) => call<{ disconnected: boolean }>("DELETE", `/${encodeURIComponent(name)}`),
};
