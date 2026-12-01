import { ShieldAlert } from "lucide-react";
import { useState } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import type { AgUiInterrupt } from "@/lib/api";
import {
  type JsonObject,
  allowsDecision,
  argLabels,
  checkArgs,
  editMode,
  formatArgs,
  isPlainObject,
  parseArgs,
  revealInvisible,
  sameJson,
  viewArg,
} from "@/lib/approval-args";
import type { InterruptRendererProps } from "@/lib/interrupts";

type Action = { name?: string; args?: unknown };

type Draft = { kind: "fields"; fields: Record<string, string> } | { kind: "json"; text: string };

type Edit = { args?: JsonObject; error: string | null; changed: boolean };

function describe(interrupt: AgUiInterrupt) {
  const action = (interrupt.metadata?.action ?? {}) as Action;
  return {
    tool: action.name,
    args: action.args,
    message: interrupt.message,
    mode: editMode(interrupt.metadata, action.args),
    schema: interrupt.metadata?.args_schema,
  };
}

function startDraft(interrupt: AgUiInterrupt): Draft | null {
  const { args, mode } = describe(interrupt);
  if (mode === "none" || !isPlainObject(args)) return null;
  return mode === "fields"
    ? { kind: "fields", fields: { ...(args as Record<string, string>) } }
    : { kind: "json", text: formatArgs(args) };
}

function evaluate(interrupt: AgUiInterrupt, draft: Draft): Edit {
  const { args: original, schema } = describe(interrupt);
  const parsed =
    draft.kind === "fields"
      ? { args: draft.fields as JsonObject, error: checkArgs(draft.fields, schema) }
      : parseArgs(draft.text, schema);
  if (parsed.error || !parsed.args) return { error: parsed.error, changed: true };
  return { args: parsed.args, error: null, changed: !sameJson(parsed.args, original) };
}

/** The exact text, never markdown or HTML; invisible and bidi characters shown as `\uXXXX`. */
function Exact({ text }: { text: string }) {
  return revealInvisible(text).map((segment, i) =>
    segment.hidden ? (
      <mark key={i} className="bg-destructive/20 rounded px-0.5 font-mono" title="Invisible character">
        {segment.text}
      </mark>
    ) : (
      <span key={i}>{segment.text}</span>
    ),
  );
}

function ArgValue({ value }: { value: unknown }) {
  const view = viewArg(value);
  if (view.kind === "list") {
    return (
      <ul className="list-disc pl-4">
        {view.items.map((item, i) => (
          <li key={i} className="break-words whitespace-pre-wrap">
            <Exact text={item} />
          </li>
        ))}
      </ul>
    );
  }
  if (view.kind === "json") {
    return (
      <pre className="font-mono text-xs break-all whitespace-pre-wrap">
        <Exact text={view.text} />
      </pre>
    );
  }
  return (
    <div className="break-words whitespace-pre-wrap">
      <Exact text={view.text} />
    </div>
  );
}

/**
 * The exact arguments, one labelled field per argument (lists as bullets, nested values as
 * JSON); arguments that aren't an object show as formatted JSON. The card list around it scrolls
 * (see `ApprovalRenderer`).
 */
function ArgsView({ value }: { value: unknown }) {
  const box = "bg-muted/40 mt-2 overflow-x-auto rounded-lg border px-3 py-2";
  if (!isPlainObject(value)) {
    return (
      <pre className={`${box} font-mono text-xs break-all whitespace-pre-wrap`}>
        <Exact text={formatArgs(value)} />
      </pre>
    );
  }
  const entries = Object.entries(value);
  const labels = argLabels(entries.map(([key]) => key));
  return (
    <dl className={`${box} grid grid-cols-[minmax(0,max-content)_minmax(0,1fr)] gap-x-4 gap-y-1.5 leading-snug`}>
      {entries.map(([key, item], i) => (
        <div key={key} className="contents">
          <dt
            className="text-muted-foreground max-w-40 pt-px text-xs font-medium break-words whitespace-pre-wrap"
            title={JSON.stringify(key)}
          >
            <Exact text={labels[i]} />
          </dt>
          <dd className="min-w-0">
            <ArgValue value={item} />
          </dd>
        </div>
      ))}
    </dl>
  );
}

function FieldsEditor({
  fields,
  onChange,
  disabled,
}: {
  fields: Record<string, string>;
  onChange: (fields: Record<string, string>) => void;
  disabled: boolean;
}) {
  return (
    <div className="mt-2 flex flex-col gap-2">
      {Object.entries(fields).map(([key, value]) => {
        const set = (next: string) => onChange({ ...fields, [key]: next });
        return (
          <label key={key} className="flex flex-col gap-1 text-xs">
            <span className="font-mono">{key}</span>
            {value.includes("\n") || value.length > 80 ? (
              <Textarea value={value} disabled={disabled} onChange={(e) => set(e.target.value)} />
            ) : (
              <Input value={value} disabled={disabled} onChange={(e) => set(e.target.value)} />
            )}
          </label>
        );
      })}
    </div>
  );
}

/**
 * Approve/deny pending `tool_approval` interrupts (one per tool call awaiting review).
 *
 * The server's LangChain HITL requests carry no tool call id, so assistant-ui can't
 * attach its built-in approval gate to a tool call; the interrupts are answered here
 * with `{approved}`. Each card shows the exact arguments as text, one labelled field per
 * argument. When the policy allows `edit` (`metadata.allowed_decisions`), an editor lets the reviewer change the arguments
 * (one field per argument when they are all strings, else the JSON), checked against
 * `metadata.args_schema` when there is one; Approve then sends `{approved: true, args}` for
 * each call whose arguments changed, and the card shows what will be sent. Closing the
 * editor discards its edits. The server checks every edit again. The cards scroll together past
 * 60% of the viewport, so Approve and Deny stay on screen however many calls or edits there are.
 */
export function ApprovalRenderer({ interrupts, respond, disabled }: InterruptRendererProps) {
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const edits: Record<string, Edit> = {};
  for (const interrupt of interrupts) {
    const draft = drafts[interrupt.id];
    if (draft) edits[interrupt.id] = evaluate(interrupt, draft);
  }
  const invalid = Object.values(edits).some((e) => e.error);
  const edited = Object.values(edits).some((e) => e.changed && e.args);
  // A policy without `reject` can't be declined: the server refuses such an answer.
  const canDeny = interrupts.every((i) => allowsDecision(i.metadata, "reject"));

  const toggle = (interrupt: AgUiInterrupt) =>
    setDrafts(({ [interrupt.id]: open, ...rest }) => {
      if (open) return rest; // closing discards the edits
      const draft = startDraft(interrupt);
      return draft ? { ...rest, [interrupt.id]: draft } : rest;
    });
  const update = (id: string, draft: Draft) => setDrafts((all) => ({ ...all, [id]: draft }));

  const approve = () =>
    respond(
      interrupts.map((i) => {
        const edit = edits[i.id];
        const payload = edit?.changed && edit.args ? { approved: true, args: edit.args } : { approved: true };
        return { interruptId: i.id, status: "resolved" as const, payload };
      }),
    );
  const deny = () =>
    respond(interrupts.map((i) => ({ interruptId: i.id, status: "resolved" as const, payload: { approved: false } })));

  return (
    <div className="flex flex-col gap-3">
      <div className="-mx-1 flex max-h-[60vh] flex-col gap-3 overflow-y-auto px-1">
        {interrupts.map((interrupt) => {
          const { tool, args, message, mode } = describe(interrupt);
          const draft = drafts[interrupt.id];
          const edit = edits[interrupt.id];
          return (
            <div key={interrupt.id} className="text-sm">
              <div className="flex items-center gap-2">
                <ShieldAlert className="size-4 shrink-0 text-(--green-50)" aria-hidden />
                <div className="min-w-0 flex-1 font-medium">{message ?? "Approval required"}</div>
                {tool && (
                  <code className="bg-muted text-muted-foreground shrink-0 rounded-md px-1.5 py-0.5 font-mono text-xs">
                    {tool}
                  </code>
                )}
              </div>
              {tool && <ArgsView value={args} />}
              {mode !== "none" && (
                <Button size="sm" variant="ghost" className="mt-1" disabled={disabled} onClick={() => toggle(interrupt)}>
                  {draft ? "Discard edits" : "Edit arguments"}
                </Button>
              )}
              {draft?.kind === "fields" && (
                <FieldsEditor
                  fields={draft.fields}
                  disabled={disabled}
                  onChange={(fields) => update(interrupt.id, { kind: "fields", fields })}
                />
              )}
              {draft?.kind === "json" && (
                <Textarea
                  className="mt-2 font-mono text-xs"
                  aria-label={`${tool ?? "Tool"} arguments (JSON)`}
                  aria-invalid={Boolean(edit?.error)}
                  value={draft.text}
                  disabled={disabled}
                  onChange={(e) => update(interrupt.id, { kind: "json", text: e.target.value })}
                />
              )}
              {edit?.error && <div className="text-destructive mt-1 text-xs">{edit.error}</div>}
              {edit?.changed && edit.args && (
                <div className="mt-2">
                  <div className="text-xs font-medium">Will send (edited):</div>
                  <ArgsView value={edit.args} />
                </div>
              )}
            </div>
          );
        })}
      </div>
      <div className="flex justify-end gap-2">
        <Button
          size="sm"
          variant="secondary"
          disabled={disabled || !canDeny}
          title={canDeny ? undefined : "This call's policy doesn't allow declining it."}
          onClick={deny}
        >
          Deny
        </Button>
        <Button size="sm" disabled={disabled || invalid} onClick={approve}>
          {edited ? "Approve edited" : "Approve"}
        </Button>
      </div>
    </div>
  );
}
