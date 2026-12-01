import { useRef, useState } from "react";
import type { ComponentType } from "react";
import { Button } from "@/components/ui/button";
import type { AgUiInterrupt } from "@/lib/api";
import type { InterruptRendererProps } from "@/lib/interrupts";

/** How the browser can get the credential: `acquire` from the backend's `credential_required`. */
export type Acquire = { method: string; provider?: string; [key: string]: unknown };

/**
 * Gets a credential for the user (e.g. opens an OAuth consent popup) and resolves to whether
 * it was acquired. Registered by frontend plugins by `acquire.method` (`credentialAcquirers`).
 * The secret never comes back here: the backend finds it through its resolver chain on resume.
 */
export type CredentialAcquirer = (args: { interrupt: AgUiInterrupt; acquire: Acquire }) => Promise<boolean>;

/** The backend's interrupt payload (ag-ui-langgraph keeps it under `metadata.langgraph.raw`). */
function payloadOf(interrupt: AgUiInterrupt): Record<string, unknown> {
  const langgraph = interrupt.metadata?.langgraph as { raw?: unknown } | undefined;
  const raw = langgraph?.raw;
  return raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
}

function acquireOf(interrupt: AgUiInterrupt): Acquire {
  const acquire = payloadOf(interrupt).acquire as Partial<Acquire> | undefined;
  return { ...acquire, method: typeof acquire?.method === "string" ? acquire.method : "unknown" };
}

/**
 * Which credential the interrupt asks for (`{kind, provider, target, scopes, fields}`). The answer echoes it:
 * the backend counts `acquired` only for the credential the answer names.
 */
function credentialOf(interrupt: AgUiInterrupt): unknown {
  return payloadOf(interrupt).credential ?? null;
}

/**
 * Interrupts that one Connect satisfies: same method and provider (parallel tool calls, or one
 * consent for several targets). Each is still answered with its own `credential`.
 */
function groupByAcquire(interrupts: AgUiInterrupt[]): [string, AgUiInterrupt[]][] {
  const groups = new Map<string, AgUiInterrupt[]>();
  for (const interrupt of interrupts) {
    const acquire = acquireOf(interrupt);
    const key = `${acquire.method}:${acquire.provider ?? ""}`;
    groups.set(key, [...(groups.get(key) ?? []), interrupt]);
  }
  return [...groups];
}

/**
 * The base renderer for `credential_required` (contract: docs/guides/credentials.md).
 *
 * Connect runs the acquirer registered for `acquire.method` once per method and provider, then
 * answers every interrupt in that group with `{acquired, credential}` (its own identity). With no acquirer for the method, the
 * button is "Retry" (answers `{acquired: true}`; the backend checks again and never prompts a
 * second time for the same tool call). Cancel answers `{acquired: false}`, also while an acquirer
 * is still running (e.g. a consent popup the user closed): its later result is then ignored.
 */
export function credentialRequiredRenderer(
  acquirers: Record<string, CredentialAcquirer>,
): ComponentType<InterruptRendererProps> {
  function CredentialRequiredRenderer({ interrupts, respond, disabled }: InterruptRendererProps) {
    const [pending, setPending] = useState<string | null>(null);
    const [error, setError] = useState<string | null>(null);
    // Attempt counter per group: Cancel (or a new Connect) supersedes a running acquirer, whose
    // later result is then ignored. Nothing is marked answered before `respond` settles, so a
    // failed resume submit leaves the prompt retryable (error shown, buttons live).
    const attempts = useRef(new Map<string, number>());

    const idsOf = (group: AgUiInterrupt[]) => group.map((i) => i.id).join(",");
    const nextAttempt = (ids: string) => {
      const attempt = (attempts.current.get(ids) ?? 0) + 1;
      attempts.current.set(ids, attempt);
      return attempt;
    };
    const showError = (err: unknown) => setError(err instanceof Error ? err.message : String(err));
    const answer = (group: AgUiInterrupt[], acquired: boolean) =>
      respond(
        group.map((i) => ({
          interruptId: i.id,
          status: "resolved" as const,
          payload: { acquired, credential: credentialOf(i) },
        })),
      );

    const connect = async (key: string, group: AgUiInterrupt[]) => {
      const ids = idsOf(group);
      const attempt = nextAttempt(ids);
      const current = () => attempts.current.get(ids) === attempt;
      const acquire = acquireOf(group[0]);
      const acquirer = acquirers[acquire.method];
      setPending(key);
      setError(null);
      try {
        const acquired = acquirer ? await acquirer({ interrupt: group[0], acquire }) : true;
        if (!current()) return;
        await answer(group, acquired);
      } catch (err) {
        if (current()) showError(err);
      } finally {
        if (current()) setPending(null);
      }
    };

    const cancel = async (group: AgUiInterrupt[]) => {
      nextAttempt(idsOf(group));
      setPending(null);
      setError(null);
      try {
        await answer(group, false);
      } catch (err) {
        showError(err);
      }
    };

    return (
      <div className="flex flex-col gap-3">
        {groupByAcquire(interrupts).map(([key, group]) => {
          const acquire = acquireOf(group[0]);
          const tools = [...new Set(group.map((i) => payloadOf(i).tool).filter(Boolean))];
          const messages = [...new Set(group.map((i) => i.message ?? "This tool needs a credential."))];
          const label = acquirers[acquire.method] ? "Connect" : "Retry";
          return (
            <div key={key} className="flex flex-col gap-2 text-sm">
              {messages.map((message) => (
                <div key={message} className="font-medium">
                  {message}
                </div>
              ))}
              {tools.length > 0 && (
                <div className="text-muted-foreground font-mono text-xs">{tools.join(", ")}</div>
              )}
              <div className="flex gap-2">
                <Button size="sm" disabled={disabled || pending !== null} onClick={() => void connect(key, group)}>
                  {pending === key ? "Connecting…" : label}
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={disabled || (pending !== null && pending !== key)}
                  onClick={() => void cancel(group)}
                >
                  Cancel
                </Button>
              </div>
            </div>
          );
        })}
        {error && <div className="text-destructive text-sm">{error}</div>}
      </div>
    );
  }
  return CredentialRequiredRenderer;
}
