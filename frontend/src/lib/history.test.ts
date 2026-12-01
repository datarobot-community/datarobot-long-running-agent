// node --test (npm test): Node strips the types, so this runs with no build step or test library.
import assert from "node:assert/strict";
import { describe, test } from "node:test";

import type { AgUiInterrupt, ThreadHistory } from "./api.ts";
import { toThreadMessages } from "./history.ts";

const sent = { to: ["a@example.com"], subject: "Hi", body: "Hello", nested: { b: 1, a: 2 } };
// As the thread store returns it: keys sorted, nested ones too.
const stored = { body: "Hello", nested: { a: 2, b: 1 }, subject: "Hi", to: ["a@example.com"] };

const messages = [
  { id: "u1", role: "user", content: "Email Ann" },
  {
    id: "a1",
    role: "assistant",
    content: "",
    toolCalls: [{ id: "c1", type: "function", function: { name: "send_email", arguments: JSON.stringify(sent) } }],
  },
];

const approval = (args: unknown): AgUiInterrupt => ({
  id: "i1",
  reason: "tool_approval",
  metadata: { action: { name: "send_email", args }, allowed_decisions: ["approve", "reject"] },
});

/** The interrupts `toThreadMessages` put on the last assistant message. */
function pending(history: ThreadHistory): AgUiInterrupt[] {
  const thread = toThreadMessages(history);
  const assistant = thread.findLast((m) => m.role === "assistant");
  assert.ok(assistant);
  assert.deepEqual(assistant.status, { type: "requires-action", reason: "interrupt" });
  const custom = assistant.metadata.custom as { agui?: { interrupts?: AgUiInterrupt[] } };
  return custom.agui?.interrupts ?? [];
}

function argsOf(interrupt: AgUiInterrupt): Record<string, unknown> {
  const action = interrupt.metadata?.action as { args?: Record<string, unknown> } | undefined;
  assert.ok(action?.args);
  return action.args;
}

describe("toThreadMessages", () => {
  test("a reopened approval's arguments are back in the tool call's order", () => {
    const [interrupt] = pending({ messages, interrupt: [approval(stored)], state: null });
    assert.ok(interrupt);
    assert.deepEqual(Object.keys(argsOf(interrupt)), ["to", "subject", "body", "nested"]);
    assert.deepEqual(Object.keys(argsOf(interrupt).nested as object), ["b", "a"]);
    assert.deepEqual(argsOf(interrupt), stored);
    assert.deepEqual(interrupt.metadata?.allowed_decisions, ["approve", "reject"]);
  });

  test("arguments no tool call matches keep the stored order", () => {
    const changed = { ...stored, subject: "Changed" };
    const [interrupt] = pending({ messages, interrupt: [approval(changed)], state: null });
    assert.ok(interrupt);
    assert.deepEqual(Object.keys(argsOf(interrupt)), Object.keys(changed));
  });

  test("an interrupt that isn't a tool approval is passed through", () => {
    const other: AgUiInterrupt = { id: "i2", reason: "ask_user", message: "Which Ann?" };
    assert.deepEqual(pending({ messages, interrupt: [other], state: null }), [other]);
  });
});
