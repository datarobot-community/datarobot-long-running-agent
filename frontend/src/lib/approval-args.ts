/**
 * Tool approval arguments: what the approval card shows and how a reviewer's edit is checked.
 *
 * Pure functions (no imports), tested in `approval-args.test.ts` (`npm test`, Node's own
 * `node --test`). The server re-checks every edit against the same metadata
 * (`ToolApprovalHandler`); this is the reviewer's early feedback, not the gate.
 */

export type JsonObject = Record<string, unknown>;

/** How a tool call's args can be edited: not at all, one field per string arg, or as JSON. */
export type EditMode = "none" | "fields" | "json";

export function isPlainObject(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * `"none"` unless the policy (`metadata.allowed_decisions`) allows `"edit"` and the args are an
 * object; then `"fields"` when every value is a string, else `"json"`.
 */
export function editMode(metadata: unknown, args: unknown): EditMode {
  const allowed = isPlainObject(metadata) ? metadata.allowed_decisions : undefined;
  if (!Array.isArray(allowed) || !allowed.includes("edit") || !isPlainObject(args)) return "none";
  return Object.values(args).every((v) => typeof v === "string") ? "fields" : "json";
}

/**
 * Whether the policy (`metadata.allowed_decisions`) lists `decision`; true when the metadata
 * names no policy (older servers, plugin interrupts), which then decides on its own.
 */
export function allowsDecision(metadata: unknown, decision: string): boolean {
  const allowed = isPlainObject(metadata) ? metadata.allowed_decisions : undefined;
  return !Array.isArray(allowed) || allowed.includes(decision);
}

function typeOf(value: unknown): string {
  if (value === null) return "null";
  if (Array.isArray(value)) return "array";
  if (typeof value === "number") return Number.isInteger(value) ? "integer" : "number";
  return typeof value;
}

function hasType(value: unknown, type: string): boolean {
  const actual = typeOf(value);
  return actual === type || (type === "number" && actual === "integer");
}

/**
 * Why `value` doesn't fit `schema`, or null. A minimal JSON Schema check for the shapes tool
 * args use: an object, `required`, `properties.*.type` (one type or a list), `enum`, and
 * `additionalProperties: false`. Other keywords are ignored (the server checks the full schema).
 */
export function checkArgs(value: unknown, schema?: unknown): string | null {
  if (!isPlainObject(value)) return "Arguments must be a JSON object.";
  if (!isPlainObject(schema)) return null;
  const properties = isPlainObject(schema.properties) ? schema.properties : {};
  for (const key of Array.isArray(schema.required) ? schema.required : []) {
    if (typeof key === "string" && !(key in value)) return `Missing required argument "${key}".`;
  }
  for (const [key, item] of Object.entries(value)) {
    const spec = properties[key];
    if (spec === undefined) {
      if (schema.additionalProperties === false) return `Unexpected argument "${key}".`;
      continue;
    }
    if (!isPlainObject(spec)) continue;
    const types = typeof spec.type === "string" ? [spec.type] : Array.isArray(spec.type) ? spec.type : [];
    if (types.length && !types.some((t) => typeof t === "string" && hasType(item, t))) {
      return `"${key}" must be ${types.join(" or ")}.`;
    }
    if (Array.isArray(spec.enum) && !spec.enum.some((e) => JSON.stringify(e) === JSON.stringify(item))) {
      return `"${key}" must be one of ${spec.enum.map((e) => JSON.stringify(e)).join(", ")}.`;
    }
  }
  return null;
}

/** Order-insensitive deep equality for JSON values (an edit back to the original is no edit). */
export function sameJson(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (Array.isArray(a) || Array.isArray(b)) {
    return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v, i) => sameJson(v, b[i]));
  }
  if (isPlainObject(a) && isPlainObject(b)) {
    const keys = Object.keys(a);
    return keys.length === Object.keys(b).length && keys.every((k) => k in b && sameJson(a[k], b[k]));
  }
  return false;
}

/**
 * `args` with its keys in the order the model wrote them: the arguments of the last tool call
 * named `name` in `messages` (AG-UI messages) whose arguments equal `args`, or `args` as is when
 * none does. A reopened thread's pending interrupt comes from the thread store, which doesn't keep
 * object key order; a tool call's `arguments` is a JSON string, so its order survives.
 */
export function inCallOrder(args: JsonObject, name: string, messages: unknown[]): JsonObject {
  for (let m = messages.length - 1; m >= 0; m--) {
    const message = messages[m];
    const calls = isPlainObject(message) && Array.isArray(message.toolCalls) ? message.toolCalls : [];
    for (let c = calls.length - 1; c >= 0; c--) {
      const fn = isPlainObject(calls[c]) ? (calls[c] as JsonObject).function : undefined;
      if (!isPlainObject(fn) || fn.name !== name || typeof fn.arguments !== "string") continue;
      let sent: unknown;
      try {
        sent = JSON.parse(fn.arguments);
      } catch {
        continue;
      }
      if (isPlainObject(sent) && sameJson(sent, args)) return sent;
    }
  }
  return args;
}

/** Parse the JSON editor's text: the args object, or why not. */
export function parseArgs(text: string, schema?: unknown): { args?: JsonObject; error: string | null } {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return { error: "Not valid JSON." };
  }
  const error = checkArgs(value, schema);
  return error ? { error } : { args: value as JsonObject, error: null };
}

/** The exact args as text: pretty JSON, or a string as is. */
export function formatArgs(args: unknown): string {
  if (typeof args === "string") return args;
  return JSON.stringify(args, null, 2) ?? String(args);
}

/**
 * An argument name as a field label: `key_points` and `keyPoints` become "Key points". Words in
 * capitals (`URL`, `ID`, the `HTTP` of `getHTTPResponse`) stay as they are. A key holding an
 * invisible or bidi character (see `revealInvisible`) is its own label, so the card can show it.
 */
export function humanizeKey(key: string): string {
  if (key.search(INVISIBLE) >= 0) return key;
  const words = key
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2")
    .split(/[\s_-]+/)
    .filter(Boolean)
    .map((w) => (w === w.toUpperCase() ? w : w.toLowerCase()));
  if (!words.length) return key;
  return [words[0].charAt(0).toUpperCase() + words[0].slice(1), ...words.slice(1)].join(" ");
}

/**
 * How the approval card shows one argument value: `text` as is (a plain string, or a number,
 * boolean or null as JSON), `list` one item per bullet (a non-empty array of plain strings,
 * numbers and booleans), or `json` as formatted JSON (anything else). A string is plain unless
 * it could be misread without quotes: empty or only whitespace (it would look missing), spaces or
 * tabs at the start or end (they can't be seen), control characters other than tab and line breaks
 * (JSON shows them as `\uXXXX`), or text that reads as a JSON number, boolean or null, such as
 * `false`, `3` or `null` (it would look like that value, not a string). Text holding a JSON object
 * or array, such as a file's contents, stays plain text.
 */
export type ArgView = { kind: "text"; text: string } | { kind: "list"; items: string[] } | { kind: "json"; text: string };

// C0 controls other than tab, newline and carriage return, and DEL.
// eslint-disable-next-line no-control-regex -- matching them is the point.
const CONTROL = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/;

// A space or tab (any whitespace but a line break) at the very start or end.
const EDGE_SPACE = /^[^\S\r\n]|[^\S\r\n]$/;

function isPlainText(s: string): boolean {
  if (s.trim() === "" || EDGE_SPACE.test(s) || CONTROL.test(s)) return false;
  let parsed: unknown;
  try {
    parsed = JSON.parse(s);
  } catch {
    return true;
  }
  return typeof parsed === "string" || (typeof parsed === "object" && parsed !== null);
}

const isListItem = (v: unknown) =>
  (typeof v === "string" && isPlainText(v)) || typeof v === "number" || typeof v === "boolean";

export function viewArg(value: unknown): ArgView {
  if (typeof value === "string" && isPlainText(value)) return { kind: "text", text: value };
  if (typeof value === "number" || typeof value === "boolean" || value === null) {
    return { kind: "text", text: JSON.stringify(value) };
  }
  if (Array.isArray(value) && value.length && value.every(isListItem)) {
    return { kind: "list", items: value.map((v) => (typeof v === "string" ? v : JSON.stringify(v))) };
  }
  return { kind: "json", text: typeof value === "string" ? JSON.stringify(value) : formatArgs(value) };
}

/**
 * The field label for each argument key: `humanizeKey(key)`, or the key itself when two keys
 * would get the same label (`to` and ` to`, `due_date` and `dueDate`), so the reviewer can tell
 * them apart.
 */
export function argLabels(keys: string[]): string[] {
  const labels = keys.map(humanizeKey);
  const counts = new Map<string, number>();
  for (const label of labels) counts.set(label, (counts.get(label) ?? 0) + 1);
  return labels.map((label, i) => ((counts.get(label) ?? 0) > 1 ? keys[i] : label));
}

// Invisible and bidi control characters JSON.stringify leaves as they are: text in model-built
// args (from external systems) can hide or reorder what the reviewer reads with them. Soft
// hyphen, Arabic letter mark, Mongolian vowel separator, zero-width and bidi controls, word
// joiners, line/paragraph separators, BOM, C1 controls and the Unicode tag block (used to
// smuggle hidden ASCII). Escapes only, so the class itself stays reviewable.
const INVISIBLE =
  /[\u00AD\u061C\u180E\u200B-\u200F\u2028-\u202E\u2060-\u2064\u2066-\u206F\uFEFF\u0080-\u009F\u{E0000}-\u{E007F}]/gu;

export type Segment = { text: string; hidden: boolean };

/** `text` split so each invisible/bidi character becomes a visible `\uXXXX` segment. */
export function revealInvisible(text: string): Segment[] {
  const segments: Segment[] = [];
  let last = 0;
  for (const match of text.matchAll(INVISIBLE)) {
    const index = match.index ?? 0;
    if (index > last) segments.push({ text: text.slice(last, index), hidden: false });
    const point = match[0].codePointAt(0) ?? 0;
    const code = point.toString(16).toUpperCase().padStart(4, "0");
    segments.push({ text: point > 0xffff ? `\\u{${code}}` : `\\u${code}`, hidden: true });
    last = index + match[0].length;
  }
  if (last < text.length) segments.push({ text: text.slice(last), hidden: false });
  return segments;
}
