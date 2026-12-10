// node --test (npm test).
import assert from "node:assert/strict";
import { test } from "node:test";

import { lastValueFrom, of, toArray } from "rxjs";

import { trackMemoryRecall, useMemoryRecall } from "./memory-recall.ts";

test("recalled memories are recorded by user message id; events pass through", async () => {
  const events = [
    {
      type: "CUSTOM",
      name: "memory_recall",
      value: { messageId: "u1", memories: ["Favorite color is teal"] },
    },
    { type: "RUN_FINISHED" },
  ];
  const next = { run: () => of(...events) };
  const out = await lastValueFrom(
    trackMemoryRecall({} as never, next as never).pipe(toArray()),
  );
  assert.deepEqual(out, events);
  assert.deepEqual(useMemoryRecall.getState().u1, ["Favorite color is teal"]);
});
