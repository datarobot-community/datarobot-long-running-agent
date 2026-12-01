import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import type { InterruptRendererProps } from "@/lib/interrupts";

type A2AMeta = { agent?: string };

/**
 * A remote A2A agent's question (`a2a_input_required`): free text, answered as `{text}`.
 * A remote approval keeps its own renderer; a remote credential prompt comes here (it can't be
 * acquired on this instance), and any answer declines it.
 */
export function A2AInputRenderer({ interrupts, respond, disabled }: InterruptRendererProps) {
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const ready = interrupts.every((i) => (answers[i.id] ?? "").trim());
  const send = () =>
    respond(interrupts.map((i) => ({ interruptId: i.id, status: "resolved" as const, payload: { text: answers[i.id] } })));
  const cancel = () => respond(interrupts.map((i) => ({ interruptId: i.id, status: "cancelled" as const })));

  return (
    <div className="flex flex-col gap-3 text-sm">
      {interrupts.map((i) => {
        const agent = (i.metadata?.a2a as A2AMeta | undefined)?.agent;
        return (
          <label key={i.id} className="flex flex-col gap-1">
            <span className="font-medium">{i.message ?? "The remote agent needs input."}</span>
            {agent && <span className="text-muted-foreground text-xs">Asked by {agent}</span>}
            <Textarea
              value={answers[i.id] ?? ""}
              disabled={disabled}
              onChange={(e) => setAnswers((a) => ({ ...a, [i.id]: e.target.value }))}
            />
          </label>
        );
      })}
      <div className="flex gap-2">
        <Button size="sm" disabled={disabled || !ready} onClick={send}>
          Send
        </Button>
        <Button size="sm" variant="secondary" disabled={disabled} onClick={cancel}>
          Cancel
        </Button>
      </div>
    </div>
  );
}
