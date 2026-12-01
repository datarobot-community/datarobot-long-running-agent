import type { ThreadMessage } from "@assistant-ui/react";
import type { AgUiInterrupt, ThreadHistory } from "./api";
import { inCallOrder, isPlainObject } from "./approval-args.ts";
import { withoutPinnedSkills } from "./pinned-skills.ts";
import { nestSubagentHistory } from "./subagents.ts";

/** A stored tool approval with its arguments back in the order of the tool call (see `inCallOrder`). */
function inModelOrder(interrupt: AgUiInterrupt, messages: unknown[]): AgUiInterrupt {
  const action = interrupt.metadata?.action;
  if (!isPlainObject(action) || typeof action.name !== "string" || !isPlainObject(action.args)) return interrupt;
  const args = inCallOrder(action.args, action.name, messages);
  return { ...interrupt, metadata: { ...interrupt.metadata, action: { ...action, args } } };
}

/**
 * Convert server-stored AG-UI messages into assistant-ui thread messages.
 *
 * If the thread is paused on an interrupt (e.g. a tool awaiting approval), mark the last
 * assistant message the way the AG-UI runtime does for a live interrupt, so the approval
 * prompt reappears when a paused thread is reopened, with each tool call's arguments in the order
 * the model wrote them, as during the live run. Attributed subagent messages are nested
 * on the tool call they answer (see `nestSubagentHistory`). Pinned skill messages (a skill
 * command's SKILL.md) are left out, as they are live.
 */
export function toThreadMessages(history: ThreadHistory, showThinking = true): ThreadMessage[] {
  const messages = nestSubagentHistory(withoutPinnedSkills(history.messages), showThinking);
  const interrupts = history.interrupt?.map((i) => inModelOrder(i, history.messages));
  if (!interrupts?.length) return messages;

  const index = messages.findLastIndex((m) => m.role === "assistant");
  if (index < 0) return messages;
  const assistant = messages[index]!;
  const custom = (assistant.metadata.custom ?? {}) as Record<string, unknown>;
  const agui = (custom.agui ?? {}) as Record<string, unknown>;
  messages[index] = {
    ...assistant,
    status: { type: "requires-action", reason: "interrupt" },
    metadata: { ...assistant.metadata, custom: { ...custom, agui: { ...agui, interrupts } } },
  } as ThreadMessage;
  return messages;
}
