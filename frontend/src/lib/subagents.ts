import { EventType, type BaseEvent, type Message, type MessagesSnapshotEvent } from "@ag-ui/client";
import type { MiddlewareFunction } from "@ag-ui/client";
import { fromThreadMessageLike, generateId, type ThreadMessage, type ThreadMessageLike } from "@assistant-ui/react";
import { fromAgUiMessages } from "@assistant-ui/react-ag-ui";
import { map } from "rxjs";

/**
 * Attributed subagent runs (the server's `subagent_visibility="attributed"`).
 *
 * Live, `@assistant-ui/react-ag-ui` builds each run from the SUBAGENT_* events and the events
 * tagged with its `subagentRunId`, and nests it on the delegating `task` tool call. The
 * server also appends the subagents' messages (tagged) to every MESSAGES_SNAPSHOT, which this
 * runtime version imports as top-level messages: the subagent's work would show twice, the
 * last assistant message would no longer be the one holding a pending interrupt, and the
 * next request would send the subagent's messages back untagged, as main-agent history.
 */

type Tagged = Message & { subagentRunId?: string; subagent?: SubagentInfo };
type SubagentInfo = { name?: string; description?: string; parentToolCallId?: string };

const isSubagentMessage = (m: Message) => (m as Tagged).subagentRunId !== undefined;

/** HttpAgent middleware: drop subagent messages from MESSAGES_SNAPSHOT (they are already
 * nested, from the live events, and the runtime keeps them across snapshots). */
export const dropSubagentSnapshotMessages: MiddlewareFunction = (input, next) =>
  next.run(input).pipe(
    map((event: BaseEvent) => {
      if (event.type !== EventType.MESSAGES_SNAPSHOT) return event;
      const snapshot = event as MessagesSnapshotEvent;
      if (!snapshot.messages.some(isSubagentMessage)) return event;
      return { ...snapshot, messages: snapshot.messages.filter((m) => !isSubagentMessage(m)) } as BaseEvent;
    }),
  );

const COMPLETE = { type: "complete", reason: "unknown" } as const;

type WireMessage = { role?: string; toolCalls?: { id: string }[]; toolCallId?: string };

/** A run's messages with each tool call followed by its result, then the rest in order.
 * Messages kept from an earlier run (e.g. the call a subagent made before an approval
 * interrupt) come back after the resumed run's, so stored order alone can't be trusted. */
function callsFirst(messages: Message[]): Message[] {
  const wire = messages as unknown as WireMessage[];
  const callers = wire.filter((m) => m.role === "assistant" && m.toolCalls?.length);
  const ordered = callers.flatMap((caller) => [
    caller,
    ...wire.filter((m) => m.role === "tool" && caller.toolCalls!.some((c) => c.id === m.toolCallId)),
  ]);
  return [...ordered, ...wire.filter((m) => !ordered.includes(m))] as unknown as Message[];
}

/**
 * Stored history -> thread messages, with each subagent run nested on the tool call it
 * answers (the server records `subagent.parentToolCallId` on a run's messages). A run whose
 * parent call isn't found is dropped rather than shown as main-agent work.
 *
 * The latest snapshot carries only the last run's subagent messages; the server keeps
 * earlier runs' (unlisted, after the rest), and they nest by parentToolCallId all the same.
 */
export function nestSubagentHistory(messages: readonly unknown[], showThinking: boolean): ThreadMessage[] {
  const main: unknown[] = [];
  const runs = new Map<string, { info: SubagentInfo; messages: Message[] }>();
  for (const m of messages as Tagged[]) {
    if (m.subagentRunId === undefined) {
      main.push(m);
      continue;
    }
    const run = runs.get(m.subagentRunId) ?? { info: {}, messages: [] };
    run.info = { ...run.info, ...m.subagent };
    run.messages.push(m);
    runs.set(m.subagentRunId, run);
  }

  const byParent = new Map<string, ThreadMessage[]>();
  for (const [runId, run] of runs) {
    if (!run.info.parentToolCallId) continue;
    const content = fromAgUiMessages(callsFirst(run.messages), { showThinking }).flatMap((m) =>
      m.role === "assistant" && Array.isArray(m.content) ? m.content : [],
    );
    const nested = fromThreadMessageLike(
      {
        id: runId,
        role: "assistant",
        content,
        metadata: { custom: { agui: { name: run.info.name, description: run.info.description } } },
      } as ThreadMessageLike,
      runId,
      COMPLETE,
    );
    byParent.set(run.info.parentToolCallId, [...(byParent.get(run.info.parentToolCallId) ?? []), nested]);
  }

  return fromAgUiMessages(main, { showThinking }).map((like) => {
    const message = fromThreadMessageLike(like, generateId(), COMPLETE);
    if (message.role !== "assistant" || byParent.size === 0) return message;
    const content = message.content.map((part) =>
      part.type === "tool-call" && byParent.has(part.toolCallId) ? { ...part, messages: byParent.get(part.toolCallId) } : part,
    );
    return { ...message, content } as ThreadMessage;
  });
}
