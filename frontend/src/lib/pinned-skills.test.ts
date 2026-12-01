// node --test (npm test): Node strips the types, so this runs with no build step or test library.
import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { EventType, type BaseEvent, type MessagesSnapshotEvent } from "@ag-ui/client";
import { firstValueFrom, of, toArray, type Observable } from "rxjs";

import { dropPinnedSkillMessages, isPinnedSkillMessage, withoutPinnedSkills } from "./pinned-skills.ts";

const user = { id: "u1", role: "user", content: "/meeting-times Tokyo, Paris" };
const pinned = { id: "pinned-skill-0b1c", role: "user", content: '<skill name="meeting-times">…</skill>' };
const reply = { id: "a1", role: "assistant", content: "09:00 in Tokyo is…" };

describe("isPinnedSkillMessage", () => {
  test("only ids with the prefix", () => {
    assert.equal(isPinnedSkillMessage(pinned), true);
    assert.equal(isPinnedSkillMessage(user), false);
    assert.equal(isPinnedSkillMessage({ id: 3 }), false);
    assert.equal(isPinnedSkillMessage(null), false);
  });

  test("withoutPinnedSkills keeps the rest in order", () => {
    assert.deepEqual(withoutPinnedSkills([user, pinned, reply]), [user, reply]);
  });
});

describe("dropPinnedSkillMessages", () => {
  const run = async (events: BaseEvent[]) => {
    const next = { run: () => of(...events) };
    return firstValueFrom(
      (dropPinnedSkillMessages as unknown as (i: unknown, n: unknown) => Observable<BaseEvent>)({}, next).pipe(toArray()),
    );
  };

  test("drops them from MESSAGES_SNAPSHOT and leaves other events alone", async () => {
    const start = { type: EventType.RUN_STARTED } as BaseEvent;
    const snapshot = { type: EventType.MESSAGES_SNAPSHOT, messages: [user, pinned, reply] } as unknown as BaseEvent;
    const [first, second] = await run([start, snapshot]);
    assert.equal(first, start);
    assert.deepEqual((second as MessagesSnapshotEvent).messages, [user, reply]);
  });

  test("a snapshot with none passes through as is", async () => {
    const snapshot = { type: EventType.MESSAGES_SNAPSHOT, messages: [user, reply] } as unknown as BaseEvent;
    const [out] = await run([snapshot]);
    assert.equal(out, snapshot);
  });
});
