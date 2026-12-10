// node --test (npm test).
import assert from "node:assert/strict";
import { test } from "node:test";

import { lastValueFrom, of, toArray } from "rxjs";

import { trackToolProgress, useToolProgress } from "./tool-progress.ts";

test("a tool call's start and its latest progress text are recorded; events pass through", async () => {
  const events = [
    { type: "TOOL_CALL_START", toolCallId: "c1", toolCallName: "clone_repo" },
    {
      type: "CUSTOM",
      name: "tool_progress",
      value: { toolCallId: "c1", text: "Receiving objects: 10%" },
    },
    {
      type: "CUSTOM",
      name: "tool_progress",
      value: { toolCallId: "c1", text: "Receiving objects: 90%" },
    },
  ];
  const next = { run: () => of(...events) };
  const out = await lastValueFrom(
    trackToolProgress({} as never, next as never).pipe(toArray()),
  );
  assert.deepEqual(out, events);
  assert.equal(useToolProgress.getState().c1.text, "Receiving objects: 90%");
  assert.ok(useToolProgress.getState().c1.startedAt > 0);
});
