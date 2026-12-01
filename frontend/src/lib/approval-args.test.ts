// node --test (npm test): Node strips the types, so this runs with no build step or test library.
import assert from "node:assert/strict";
import { describe, test } from "node:test";

import {
  argLabels,
  allowsDecision,
  checkArgs,
  editMode,
  humanizeKey,
  inCallOrder,
  parseArgs,
  revealInvisible,
  viewArg,
} from "./approval-args.ts";

const hidden = (text: string) => ({ text, hidden: true });
const shown = (text: string) => ({ text, hidden: false });

describe("revealInvisible", () => {
  test("tag characters are one escaped segment each, not surrogate halves", () => {
    assert.deepEqual(revealInvisible("a\u{E0041}\u{E007F}b"), [
      shown("a"),
      hidden("\\u{E0041}"),
      hidden("\\u{E007F}"),
      shown("b"),
    ]);
  });

  test("word joiner and invisible operators U+2060 to U+2064", () => {
    for (let point = 0x2060; point <= 0x2064; point++) {
      const escaped = `\\u${point.toString(16).toUpperCase()}`;
      assert.deepEqual(revealInvisible(`x${String.fromCodePoint(point)}y`), [shown("x"), hidden(escaped), shown("y")]);
    }
  });

  test("soft hyphen", () => {
    assert.deepEqual(revealInvisible("\u00AD"), [hidden("\\u00AD")]);
  });

  test("bidi controls", () => {
    const cases: [string, string][] = [
      ["\u202E", "\\u202E"],
      ["\u2066", "\\u2066"],
      ["\u2069", "\\u2069"],
      ["\u200F", "\\u200F"],
      ["\u061C", "\\u061C"],
    ];
    for (const [char, escaped] of cases) assert.deepEqual(revealInvisible(char), [hidden(escaped)]);
  });

  test("C1 control and BOM", () => {
    assert.deepEqual(revealInvisible("\u0085\uFEFF"), [hidden("\\u0085"), hidden("\\uFEFF")]);
  });

  test("mixed string keeps the order", () => {
    assert.deepEqual(revealInvisible("a\u202Eb\u00ADc"), [
      shown("a"),
      hidden("\\u202E"),
      shown("b"),
      hidden("\\u00AD"),
      shown("c"),
    ]);
  });

  test("an ordinary astral character stays visible and whole", () => {
    assert.deepEqual(revealInvisible("x\u{1F600}y"), [shown("x\u{1F600}y")]);
  });

  test("plain and empty text", () => {
    assert.deepEqual(revealInvisible("plain text"), [shown("plain text")]);
    assert.deepEqual(revealInvisible(""), []);
  });
});

describe("editMode", () => {
  const editable = { allowed_decisions: ["approve", "edit", "reject"] };

  test("none unless the policy allows edit", () => {
    assert.equal(editMode({ allowed_decisions: ["approve", "reject"] }, { a: "x" }), "none");
    assert.equal(editMode({}, { a: "x" }), "none");
    assert.equal(editMode(undefined, { a: "x" }), "none");
    assert.equal(editMode(null, { a: "x" }), "none");
    assert.equal(editMode("edit", { a: "x" }), "none");
    assert.equal(editMode(["edit"], { a: "x" }), "none");
  });

  test("none when the args are not an object", () => {
    for (const args of [null, undefined, [], "x", 1]) assert.equal(editMode(editable, args), "none");
  });

  test("fields when every value is a string, json otherwise", () => {
    assert.equal(editMode(editable, { a: "x", b: "y" }), "fields");
    assert.equal(editMode(editable, {}), "fields");
    assert.equal(editMode({ allowed_decisions: ["edit"] }, { a: "x" }), "fields");
    assert.equal(editMode(editable, { a: "x", n: 1 }), "json");
    assert.equal(editMode(editable, { a: null }), "json");
    assert.equal(editMode(editable, { a: { b: "c" } }), "json");
  });
});

describe("checkArgs", () => {
  const schema = {
    type: "object",
    properties: {
      target: { type: "string", enum: ["prod", "staging"] },
      count: { type: "number" },
      note: { type: ["string", "null"] },
    },
    required: ["target"],
    additionalProperties: false,
  };

  test("non-object JSON is flagged", () => {
    for (const value of [[], null, "s", 1, true]) {
      assert.equal(checkArgs(value), "Arguments must be a JSON object.");
      assert.equal(checkArgs(value, schema), "Arguments must be a JSON object.");
    }
  });

  test("no schema: any object passes", () => {
    assert.equal(checkArgs({ anything: 1 }), null);
  });

  test("valid args pass; an integer counts as a number", () => {
    assert.equal(checkArgs({ target: "prod", count: 2, note: null }, schema), null);
    assert.equal(checkArgs({ target: "prod", count: 2.5 }, schema), null);
  });

  test("missing required, wrong type, enum miss, unknown key", () => {
    assert.equal(checkArgs({ count: 1 }, schema), 'Missing required argument "target".');
    assert.equal(checkArgs({ target: "prod", count: "1" }, schema), '"count" must be number.');
    assert.equal(checkArgs({ target: "prod", note: 1 }, schema), '"note" must be string or null.');
    assert.equal(checkArgs({ target: "dev" }, schema), '"target" must be one of "prod", "staging".');
    assert.equal(checkArgs({ target: "prod", extra: 1 }, schema), 'Unexpected argument "extra".');
  });

  // args_schema_for(deploy_like) from tests/backend/server/test_interrupts.py, as the server sends it.
  const derived = {
    $defs: {
      Inner: {
        properties: {
          key: { title: "Key", type: "string" },
          count: { default: 0, title: "Count", type: "integer" },
        },
        required: ["key"],
        title: "Inner",
        type: "object",
        additionalProperties: false,
      },
    },
    description: "Deploy a thing.",
    properties: {
      project: { title: "Project", type: "string" },
      labels: { default: [], items: { type: "string" }, title: "Labels", type: "array" },
      inner: { anyOf: [{ $ref: "#/$defs/Inner" }, { type: "null" }], default: null },
      priority: { default: 3, title: "Priority", type: "integer" },
    },
    required: ["project"],
    title: "deploy",
    type: "object",
    additionalProperties: false,
  };

  test("a schema derived by args_schema_for gives no false errors", () => {
    assert.equal(checkArgs({ project: "OPS" }, derived), null);
    assert.equal(checkArgs({ project: "OPS", labels: ["a"], inner: { key: "k", count: 1 }, priority: 2 }, derived), null);
    assert.equal(checkArgs({ project: "OPS", inner: null }, derived), null);
    assert.equal(checkArgs({ project: "OPS", priority: 1.5 }, derived), '"priority" must be integer.');
    assert.equal(checkArgs({ project: "OPS", runtime: {} }, derived), 'Unexpected argument "runtime".');
  });
});

describe("parseArgs and allowsDecision", () => {
  test("parseArgs", () => {
    assert.deepEqual(parseArgs("{"), { error: "Not valid JSON." });
    assert.deepEqual(parseArgs("[1]"), { error: "Arguments must be a JSON object." });
    assert.deepEqual(parseArgs('{"a": 1}'), { args: { a: 1 }, error: null });
  });

  test("allowsDecision", () => {
    assert.equal(allowsDecision(undefined, "reject"), true);
    assert.equal(allowsDecision({}, "reject"), true);
    assert.equal(allowsDecision({ allowed_decisions: ["approve"] }, "reject"), false);
    assert.equal(allowsDecision({ allowed_decisions: ["approve", "reject"] }, "reject"), true);
  });
});

describe("humanizeKey", () => {
  test("snake, kebab and camel case become a sentence-case label", () => {
    assert.equal(humanizeKey("to"), "To");
    assert.equal(humanizeKey("key_points"), "Key points");
    assert.equal(humanizeKey("discussion-points"), "Discussion points");
    assert.equal(humanizeKey("dueDate"), "Due date");
    assert.equal(humanizeKey("__private_note__"), "Private note");
  });

  test("words in capitals stay; nothing to split keeps the key", () => {
    assert.equal(humanizeKey("callback_URL"), "Callback URL");
    assert.equal(humanizeKey("ID"), "ID");
    assert.equal(humanizeKey("HTTPServer"), "HTTP server");
    assert.equal(humanizeKey("getHTTPResponse"), "Get HTTP response");
    assert.equal(humanizeKey("_"), "_");
    assert.equal(humanizeKey(""), "");
  });

  test("a key with an invisible or bidi character is its own label", () => {
    assert.equal(humanizeKey("to\uFEFF"), "to\uFEFF");
    assert.equal(humanizeKey("to\u2028"), "to\u2028");
    assert.equal(humanizeKey("re\u202Ecipient"), "re\u202Ecipient");
    assert.equal(humanizeKey("to\uFEFF"), "to\uFEFF"); // no regex state carried between calls
  });
});

describe("viewArg", () => {
  test("a non-empty string is text as is, newlines included", () => {
    assert.deepEqual(viewArg("Hello\nworld"), { kind: "text", text: "Hello\nworld" });
  });

  test("numbers, booleans and null are text as JSON", () => {
    assert.deepEqual(viewArg(3), { kind: "text", text: "3" });
    assert.deepEqual(viewArg(2.5), { kind: "text", text: "2.5" });
    assert.deepEqual(viewArg(false), { kind: "text", text: "false" });
    assert.deepEqual(viewArg(null), { kind: "text", text: "null" });
  });

  test("a list of scalars is one item per bullet, in order", () => {
    assert.deepEqual(viewArg(["a@example.com", "b@example.com"]), {
      kind: "list",
      items: ["a@example.com", "b@example.com"],
    });
    assert.deepEqual(viewArg(["x", 1, true]), { kind: "list", items: ["x", "1", "true"] });
  });

  test("empty values, nested values and lists with objects or null fall back to JSON", () => {
    assert.deepEqual(viewArg(""), { kind: "json", text: '""' });
    assert.deepEqual(viewArg([]), { kind: "json", text: "[]" });
    assert.deepEqual(viewArg({ a: 1 }), { kind: "json", text: '{\n  "a": 1\n}' });
    assert.deepEqual(viewArg([{ a: 1 }]), { kind: "json", text: '[\n  {\n    "a": 1\n  }\n]' });
    assert.deepEqual(viewArg(["a", null]), { kind: "json", text: '[\n  "a",\n  null\n]' });
  });

  test("strings that would read as another value without quotes are JSON", () => {
    assert.deepEqual(viewArg("false"), { kind: "json", text: '"false"' });
    assert.deepEqual(viewArg("3"), { kind: "json", text: '"3"' });
    assert.deepEqual(viewArg("null"), { kind: "json", text: '"null"' });
    assert.deepEqual(viewArg("   "), { kind: "json", text: '"   "' });
    assert.deepEqual(viewArg("ring\u0007"), { kind: "json", text: '"ring\\u0007"' });
  });

  test("tabs and line breaks keep a string as text", () => {
    assert.deepEqual(viewArg("a\tb\r\nc"), { kind: "text", text: "a\tb\r\nc" });
    assert.deepEqual(viewArg("line\n"), { kind: "text", text: "line\n" });
  });

  test("spaces or tabs at either end are JSON, so they can be seen", () => {
    assert.deepEqual(viewArg(" admin@example.com"), { kind: "json", text: '" admin@example.com"' });
    assert.deepEqual(viewArg("admin@example.com "), { kind: "json", text: '"admin@example.com "' });
    assert.deepEqual(viewArg("x\t"), { kind: "json", text: '"x\\t"' });
  });

  test("a string holding a JSON object, array or string stays text", () => {
    const file = '{\n  "name": "demo",\n  "tags": ["a"]\n}\n';
    assert.deepEqual(viewArg(file), { kind: "text", text: file });
    assert.deepEqual(viewArg("[1, 2]"), { kind: "text", text: "[1, 2]" });
    assert.deepEqual(viewArg('"quoted"'), { kind: "text", text: '"quoted"' });
  });

  test("a list with an empty, blank or JSON-looking string is JSON", () => {
    assert.deepEqual(viewArg(["", "a"]), { kind: "json", text: '[\n  "",\n  "a"\n]' });
    assert.deepEqual(viewArg(["1", 1]), { kind: "json", text: '[\n  "1",\n  1\n]' });
  });
});

describe("argLabels", () => {
  test("humanised labels, in order", () => {
    assert.deepEqual(argLabels(["to", "key_points"]), ["To", "Key points"]);
  });

  test("keys whose labels collide show as the keys themselves", () => {
    assert.deepEqual(argLabels(["to", " to", "subject"]), ["to", " to", "Subject"]);
    assert.deepEqual(argLabels(["due_date", "dueDate"]), ["due_date", "dueDate"]);
  });

  test("a key with an invisible character keeps it, even with no collision", () => {
    assert.deepEqual(argLabels(["to\uFEFF", "subject"]), ["to\uFEFF", "Subject"]);
  });
});

describe("inCallOrder", () => {
  const call = (name: string, args: unknown) => ({ id: "c", type: "function", function: { name, arguments: JSON.stringify(args) } });
  const sent = { to: ["a@example.com"], subject: "Hi", intro: "Hello", nested: { b: 1, a: 2 } };
  // As the thread store returns it: keys sorted by length, then bytewise (nested ones too).
  const stored = { to: ["a@example.com"], intro: "Hello", nested: { a: 2, b: 1 }, subject: "Hi" };

  test("takes the key order of the matching tool call, nested objects included", () => {
    const messages = [{ role: "user", content: "x" }, { role: "assistant", toolCalls: [call("send_email", sent)] }];
    const ordered = inCallOrder(stored, "send_email", messages);
    assert.deepEqual(Object.keys(ordered), ["to", "subject", "intro", "nested"]);
    assert.deepEqual(Object.keys(ordered.nested as object), ["b", "a"]);
    assert.deepEqual(ordered, stored);
  });

  test("args as is when no call has the same name and arguments", () => {
    for (const messages of [
      [],
      [{ role: "assistant", toolCalls: [call("other", sent)] }],
      [{ role: "assistant", toolCalls: [call("send_email", { ...sent, subject: "Changed" })] }],
      [{ role: "assistant", toolCalls: [{ function: { name: "send_email", arguments: "{not json" } }] }],
      [null, "x", { toolCalls: "no" }],
    ]) {
      assert.equal(inCallOrder(stored, "send_email", messages), stored);
    }
  });

  test("the last matching call wins", () => {
    const later = { subject: "Hi", to: ["a@example.com"], intro: "Hello", nested: { a: 2, b: 1 } };
    const messages = [
      { role: "assistant", toolCalls: [call("send_email", sent)] },
      { role: "assistant", toolCalls: [call("send_email", later)] },
    ];
    assert.deepEqual(Object.keys(inCallOrder(stored, "send_email", messages)), ["subject", "to", "intro", "nested"]);
  });
});
