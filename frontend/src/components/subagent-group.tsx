import {
  MessagePrimitive,
  ReadonlyThreadProvider,
  ThreadPrimitive,
  useAuiState,
  type ThreadMessage,
  type ToolCallMessagePart,
} from "@assistant-ui/react";
import { AlertCircleIcon, BotIcon, CheckIcon, ChevronDownIcon, LoaderIcon, XCircleIcon } from "lucide-react";
import { useState } from "react";
import { MarkdownText } from "@/components/assistant-ui/elements/markdown-text";
import { ToolFallback } from "@/components/assistant-ui/elements/tool-fallback.aui";
import {
  CollapsibleContent,
  CollapsibleRoot,
  CollapsibleTrigger,
} from "@/components/assistant-ui/elements/collapsible-root";
import type { ThreadGroupPart } from "@/components/assistant-ui/elements/thread.aui";
import { cn } from "@/lib/utils";

/**
 * Attributed subagent runs (`subagent_visibility="attributed"`), as `Thread`'s `TaskGroup`.
 *
 * `@assistant-ui/react-ag-ui` turns SUBAGENT_STARTED/FINISHED/ERROR and the events tagged with
 * a `subagentRunId` into nested messages on the delegating tool call (the `task` part's
 * `messages`): one assistant message per subagent run, whose metadata carries the
 * subagent's name and description. Each run renders as a block under the main assistant's
 * message, with its own tool calls and text, instead of in the main tool group.
 */
export function SubagentGroup({ group }: { group: ThreadGroupPart }) {
  return (
    <div data-slot="subagent-group" className="my-2 flex flex-col gap-2">
      {group.indices.map((index) => (
        <SubagentTask key={index} index={index} />
      ))}
    </div>
  );
}

// Ids of the subagent runs nested in a message's tool calls (a run's message id is its subagentRunId).
const runIds = (message: ThreadMessage) =>
  message.content.flatMap((p) => (p.type === "tool-call" ? (p.messages ?? []).map((m) => m.id) : []));

function SubagentTask({ index }: { index: number }) {
  const part = useAuiState((s) => s.message.parts[index]) as ToolCallMessagePart | undefined;
  // A run suspended on an interrupt continues in the resumed run's message, under the same
  // subagentRunId: show it there only, not also as a stale "waiting" block here.
  const later = useAuiState((s) => {
    const messages = s.thread.messages;
    const at = messages.findIndex((m) => m.id === s.message.id);
    return at < 0 ? "" : messages.slice(at + 1).flatMap(runIds).join("\n");
  });
  if (part?.type !== "tool-call" || !part.messages?.length) return null;
  const superseded = new Set(later.split("\n"));
  return (
    <>
      {part.messages
        .filter((run) => !superseded.has(run.id))
        .map((run) => (
          <SubagentRun key={run.id} run={run} part={part} />
        ))}
    </>
  );
}

type RunMeta = { name?: string; description?: string; interruptIds?: string[] };

const STATUS = {
  running: { icon: LoaderIcon, label: "Running", className: "text-muted-foreground" },
  complete: { icon: CheckIcon, label: "Done", className: "text-muted-foreground" },
  "requires-action": { icon: AlertCircleIcon, label: "Waiting for approval", className: "text-foreground" },
  incomplete: { icon: XCircleIcon, label: "Failed", className: "text-destructive" },
} as const;

function SubagentRun({ run, part }: { run: ThreadMessage; part: ToolCallMessagePart }) {
  const custom = (run.metadata.custom ?? {}) as { agui?: RunMeta };
  const args = (part.args ?? {}) as { subagent_type?: string; description?: string };
  const name = custom.agui?.name ?? args.subagent_type ?? "subagent";
  const description = custom.agui?.description ?? args.description;
  const statusType = run.status?.type ?? "complete";
  const status = STATUS[statusType] ?? STATUS.complete;
  const error = run.status?.type === "incomplete" ? run.status.error : undefined;
  const [open, setOpen] = useState(true);
  const Icon = status.icon;

  return (
    <CollapsibleRoot
      open={open}
      onOpenChange={setOpen}
      data-slot="subagent-run"
      data-status={statusType}
      data-subagent={name}
      className="border-border bg-muted/30 rounded-lg border"
    >
      <CollapsibleTrigger
        data-slot="subagent-run-trigger"
        className="group/trigger flex w-full items-center gap-2 px-3 py-2 text-start text-sm"
      >
        <BotIcon className="text-muted-foreground size-4 shrink-0" />
        <span className="min-w-0 flex-1 truncate">
          <span className="font-medium">{name}</span>
          {description && <span className="text-muted-foreground"> · {description}</span>}
        </span>
        <span
          data-slot="subagent-run-status"
          className={cn("flex shrink-0 items-center gap-1 text-xs", status.className)}
        >
          <Icon className={cn("size-3.5", statusType === "running" && "animate-spin [animation-duration:0.6s]")} />
          <span className={cn(statusType === "running" && "shimmer motion-reduce:animate-none")}>{status.label}</span>
        </span>
        <ChevronDownIcon
          className={cn(
            "text-muted-foreground size-4 shrink-0 -rotate-90 transition-transform",
            "group-data-open/trigger:rotate-0 group-data-panel-open/trigger:rotate-0",
          )}
        />
      </CollapsibleTrigger>
      <CollapsibleContent data-slot="subagent-run-content" className="border-border border-t px-3 py-2 text-sm">
        {error !== undefined && error !== null && (
          <p className="text-destructive mb-2 text-xs">{String(error)}</p>
        )}
        {/* The run is a message of its own: render its parts with the thread's primitives. */}
        <ReadonlyThreadProvider messages={[run]}>
          <ThreadPrimitive.Messages>{() => <SubagentMessage />}</ThreadPrimitive.Messages>
        </ReadonlyThreadProvider>
      </CollapsibleContent>
    </CollapsibleRoot>
  );
}

function SubagentMessage() {
  return (
    <MessagePrimitive.Root data-slot="subagent-message" className="text-foreground leading-relaxed wrap-break-word">
      <MessagePrimitive.Parts components={{ Text: MarkdownText, tools: { Fallback: ToolFallback } }} />
    </MessagePrimitive.Root>
  );
}
