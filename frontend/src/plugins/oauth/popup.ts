import type { CredentialAcquirer } from "@/components/credential-required";
import { oauthApi } from "./api";

// Must match CHANNEL in plugins/oauth/routes.py.
export const CHANNEL = "agent-oauth";
const TIMEOUT_MS = 10 * 60 * 1000; // the backend's flow TTL

// `flow` is the id /authorize returned, or null when the callback matched no flow (replayed,
// forged or expired links in any tab): only a result for a connect's own flow finishes it.
export type OAuthResult = {
  type: typeof CHANNEL;
  provider: string | null;
  flow: string | null;
  ok: boolean;
  error: string | null;
};

function isResult(data: unknown): data is OAuthResult {
  return !!data && typeof data === "object" && (data as OAuthResult).type === CHANNEL;
}

/**
 * Calls `onResult` when the callback page (popup or another tab) reports back. The provider's
 * pages may sever `window.opener` (COOP), so a BroadcastChannel is the main signal and a
 * same-origin `postMessage` the fallback. Returns the unsubscribe function.
 */
export function onOAuthResult(onResult: (result: OAuthResult) => void): () => void {
  const channel = "BroadcastChannel" in window ? new BroadcastChannel(CHANNEL) : null;
  if (channel) channel.onmessage = (e: MessageEvent) => isResult(e.data) && onResult(e.data);
  const onMessage = (e: MessageEvent) => e.origin === window.location.origin && isResult(e.data) && onResult(e.data);
  window.addEventListener("message", onMessage);
  return () => {
    channel?.close();
    window.removeEventListener("message", onMessage);
  };
}

/** Whether `connectedAt` (server time) is after `startedAt` (server time, from /authorize). */
function connectedSince(connectedAt: string | null | undefined, startedAt: string | null): boolean {
  if (!connectedAt || !startedAt) return false;
  const connected = Date.parse(connectedAt);
  const started = Date.parse(startedAt);
  return Number.isFinite(connected) && Number.isFinite(started) && connected > started;
}

let popups = 0;

/**
 * Connects `provider` in a consent popup; resolves whether it is now connected. Must be called
 * synchronously from a click (the popup opens before the first await). A blocked popup throws,
 * so the prompt stays open and the user can allow pop-ups and try again. Never sees a token.
 *
 * Each connect has its own popup window and its own flow: it finishes only on its flow's result,
 * so a sidebar connect, a second prompt or a stale callback in another tab can't settle it.
 */
export function connectProvider(provider: string): Promise<boolean> {
  popups += 1;
  const popup = window.open("", `${CHANNEL}-${Date.now().toString(36)}-${popups}`, "popup,width=520,height=720");
  if (!popup) return Promise.reject(new Error("Allow pop-ups for this site to connect, then try again."));
  return new Promise<boolean>((resolve, reject) => {
    let done = false;
    let flow: string | null = null; // set once /authorize answers; until then no result is ours
    let startedAt: string | null = null;
    const finish = (ok: boolean) => {
      if (done) return;
      done = true;
      unsubscribe();
      window.removeEventListener("focus", onFocus);
      clearTimeout(timer);
      resolve(ok);
    };
    const unsubscribe = onOAuthResult((result) => (flow !== null && result.flow === flow ? finish(result.ok) : undefined));
    // Fallback when no message arrives (finished in another tab, or messages blocked): when the
    // user comes back to the app, ask the backend. Only a connection made after this connect
    // started finishes here (an older or dropped one doesn't count). `popup.closed` is not a
    // decline, because a COOP page in the popup severs the handle and `closed` then reads true
    // while the user is still on the consent page. A cancelled consent arrives as a message; a
    // popup closed by hand waits for the timeout or the prompt's Cancel.
    const onFocus = () => {
      if (startedAt === null) return;
      oauthApi
        .providers()
        .then((list) => {
          const status = list.find((p) => p.name === provider);
          if (status?.connected && connectedSince(status.connected_at, startedAt)) finish(true);
        })
        .catch(() => undefined);
    };
    window.addEventListener("focus", onFocus);
    const timer = setTimeout(() => finish(false), TIMEOUT_MS);
    oauthApi.authorize(provider).then(
      (started) => {
        flow = started.flow;
        startedAt = started.started_at;
        popup.location.href = started.redirect_url;
      },
      (err: unknown) => {
        popup.close();
        done = true;
        unsubscribe();
        window.removeEventListener("focus", onFocus);
        clearTimeout(timer);
        reject(err instanceof Error ? err : new Error(String(err)));
      },
    );
  });
}

/** `credential_required` with `acquire.method: "oauth"`: the base renderer answers with the result. */
export const acquireOAuth: CredentialAcquirer = ({ acquire }) =>
  acquire.provider ? connectProvider(acquire.provider) : Promise.resolve(false);
