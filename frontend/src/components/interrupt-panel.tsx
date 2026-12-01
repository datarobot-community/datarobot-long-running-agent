import { useState } from "react";
import { useAuiState } from "@assistant-ui/react";
import { useAgUiInterrupts, useAgUiSubmitInterruptResponses } from "@assistant-ui/react-ag-ui";
import { Button } from "@/components/ui/button";
import type { AgUiInterrupt } from "@/lib/api";
import type { InterruptRendererProps, InterruptResponse } from "@/lib/interrupts";
import { INTERRUPT_RENDERERS } from "@/plugins";

function FallbackRenderer({ interrupts, respond, disabled }: InterruptRendererProps) {
  const answer = (status: "resolved" | "cancelled") =>
    respond(interrupts.map((i) => ({ interruptId: i.id, status, payload: status === "resolved" ? {} : undefined })));
  return (
    <div className="flex flex-col gap-2 text-sm">
      {interrupts.map((i) => (
        <div key={i.id} className="font-medium">
          {i.message ?? `The agent is waiting for input (${i.reason}).`}
        </div>
      ))}
      <div className="flex gap-2">
        <Button size="sm" disabled={disabled} onClick={() => answer("resolved")}>
          Continue
        </Button>
        <Button size="sm" variant="secondary" disabled={disabled} onClick={() => answer("cancelled")}>
          Cancel
        </Button>
      </div>
    </div>
  );
}

/**
 * Shows every pending interrupt, grouped by reason, with that reason's renderer.
 *
 * Answers are collected until every pending interrupt has one, then submitted together: the
 * server resumes all of a run's interrupts in one request.
 */
export function InterruptPanel() {
  const interrupts = useAgUiInterrupts() as AgUiInterrupt[];
  const submit = useAgUiSubmitInterruptResponses();
  const [busy, setBusy] = useState(false);
  const [answered, setAnswered] = useState<Record<string, InterruptResponse>>({});
  // The interrupt arrives with RUN_FINISHED, but the stream stays open while the server
  // persists the thread snapshot; a resume sent before it closes is rejected.
  const isRunning = useAuiState((s) => s.thread.isRunning);
  if (interrupts.length === 0) return null;

  const respond = async (responses: InterruptResponse[]) => {
    const next = { ...answered };
    for (const r of responses) next[r.interruptId] = r;
    if (!interrupts.every((i) => next[i.id])) {
      setAnswered(next);
      return;
    }
    setBusy(true);
    try {
      await submit(interrupts.map((i) => next[i.id]));
      setAnswered({});
    } finally {
      setBusy(false);
    }
  };
  const groups = new Map<string, AgUiInterrupt[]>();
  for (const i of interrupts) {
    if (!answered[i.id]) groups.set(i.reason, [...(groups.get(i.reason) ?? []), i]);
  }

  return (
    <div className="px-4 py-4">
      <div className="bg-card text-card-foreground mx-auto flex max-w-3xl flex-col gap-4 rounded-xl border border-l-4 border-l-(--green-50) p-4 shadow-sm">
        {[...groups].map(([reason, group]) => {
          const Renderer = INTERRUPT_RENDERERS[reason] ?? FallbackRenderer;
          return <Renderer key={reason} interrupts={group} respond={respond} disabled={busy || isRunning} />;
        })}
      </div>
    </div>
  );
}
