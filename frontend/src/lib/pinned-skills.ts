import { EventType, type BaseEvent, type MessagesSnapshotEvent, type MiddlewareFunction } from "@ag-ui/client";
import { map } from "rxjs";

/**
 * Skill commands. When a message starts with `/<skill>`, the server appends the skill's
 * SKILL.md as a user message with an id starting `pinned-skill-` (`PINNED_SKILL_ID_PREFIX`
 * in `backend/loader.py`). The model needs it; the transcript doesn't, so the browser
 * drops it from MESSAGES_SNAPSHOT (live) and from stored history (reload). The server keeps
 * it in the checkpoint, and a new message's id isn't in the checkpoint, so leaving it out of
 * the next request doesn't look like an edit.
 */
export const PINNED_SKILL_ID_PREFIX = "pinned-skill-";

export function isPinnedSkillMessage(message: unknown): boolean {
  const id = (message as { id?: unknown } | null)?.id;
  return typeof id === "string" && id.startsWith(PINNED_SKILL_ID_PREFIX);
}

export function withoutPinnedSkills<T>(messages: readonly T[]): T[] {
  return messages.filter((m) => !isPinnedSkillMessage(m));
}

/** HttpAgent middleware: drop pinned skill messages from MESSAGES_SNAPSHOT. */
export const dropPinnedSkillMessages: MiddlewareFunction = (input, next) =>
  next.run(input).pipe(
    map((event: BaseEvent) => {
      if (event.type !== EventType.MESSAGES_SNAPSHOT) return event;
      const snapshot = event as MessagesSnapshotEvent;
      if (!snapshot.messages.some(isPinnedSkillMessage)) return event;
      return { ...snapshot, messages: withoutPinnedSkills(snapshot.messages) } as BaseEvent;
    }),
  );
