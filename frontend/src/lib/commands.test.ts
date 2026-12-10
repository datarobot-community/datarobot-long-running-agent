// node --test (npm test): Node strips the types, so this runs with no build step or test library.
import assert from "node:assert/strict";
import { describe, test } from "node:test";

import {
  argumentHint,
  builtinCommands,
  filterCommands,
  matchCommandTrigger,
  mergeCommands,
  parseCommand,
  pluginCommands,
  resolveSend,
  type CommandContext,
  type SlashCommand,
} from "./commands.ts";

const skills = [
  { name: "meeting-times", description: "Find meeting times across time zones", argumentHint: "<cities>" },
  { name: "summarize", description: "Summarize a document", argumentHint: null },
];
const plugin: SlashCommand = { name: "connections", description: "Manage connected accounts", source: "plugin", run: () => {} };
const all = mergeCommands({ skills, builtins: "all" }, [plugin]);
const namesOf = (commands: SlashCommand[]) => commands.map((c) => c.name);

describe("mergeCommands", () => {
  test("built-ins, then plugin commands, then skills", () => {
    assert.deepEqual(namesOf(all), ["new", "rename", "delete", "theme", "help", "connections", "meeting-times", "summarize"]);
  });

  test("skills keep their argument hint and are never browser-run", () => {
    const meeting = all.find((c) => c.name === "meeting-times")!;
    assert.equal(meeting.argumentHint, "<cities>");
    assert.equal(meeting.source, "skill");
    assert.equal(meeting.run, undefined);
    assert.equal("argumentHint" in all.find((c) => c.name === "summarize")!, false);
  });

  test("builtins: none drops them all, a list keeps only those", () => {
    assert.deepEqual(namesOf(mergeCommands({ skills, builtins: "none" })), ["meeting-times", "summarize"]);
    assert.deepEqual(namesOf(mergeCommands({ skills: [], builtins: ["help", "new"] })), ["new", "help"]);
  });

  test("no config means every built-in and no skills", () => {
    assert.deepEqual(namesOf(mergeCommands(undefined)), ["new", "rename", "delete", "theme", "help"]);
  });

  test("an earlier source wins a name or an alias", () => {
    const merged = mergeCommands(
      { skills: [{ name: "help", description: "skill" }, { name: "clear", description: "skill" }, { name: "connections", description: "skill" }] },
      [plugin, { name: "theme", description: "plugin", source: "plugin" }],
    );
    assert.deepEqual(namesOf(merged), ["new", "rename", "delete", "theme", "help", "connections"]);
    assert.equal(merged.find((c) => c.name === "theme")!.source, "builtin");
    assert.equal(merged.find((c) => c.name === "connections")!.source, "plugin");
  });

  test("a disabled built-in frees its name for a skill", () => {
    const merged = mergeCommands({ skills: [{ name: "help", description: "skill help" }], builtins: ["new"] });
    assert.deepEqual(namesOf(merged), ["new", "help"]);
    assert.equal(merged[1]!.source, "skill");
  });

  test("built-in descriptions go through t", () => {
    const upper = builtinCommands((s) => s.toUpperCase());
    assert.equal(upper.find((c) => c.name === "new")!.description, "START A NEW CHAT");
  });
});

describe("pluginCommands", () => {
  test("tags commands as plugin, in plugin order, with text through t", () => {
    const run = () => {};
    const commands = pluginCommands(
      [
        { slashCommands: [{ name: "connections", description: "Manage connected accounts", run }] },
        {},
        { slashCommands: [{ name: "jobs", description: "List jobs", argumentHint: "<filter>", run }] },
      ],
      (s) => `[${s}]`,
    );
    assert.deepEqual(namesOf(commands), ["connections", "jobs"]);
    assert.ok(commands.every((c) => c.source === "plugin" && c.run === run));
    assert.equal(commands[0]!.description, "[Manage connected accounts]");
    assert.equal(commands[0]!.argumentHint, undefined);
    assert.equal(commands[1]!.argumentHint, "[<filter>]");
  });

  test("a plugin command that takes no arguments runs on send", () => {
    let ran = 0;
    const merged = mergeCommands(undefined, pluginCommands([{ slashCommands: [{ name: "connections", description: "x", run: () => ran++ }] }]));
    const result = resolveSend(merged, "/connections");
    assert.equal(result.kind, "run");
    if (result.kind === "run") result.command.run!(result.args, {} as CommandContext);
    assert.equal(ran, 1);
  });

  test("slash_builtins none keeps plugin commands and skills", () => {
    const merged = mergeCommands({ skills, builtins: "none" }, pluginCommands([{ slashCommands: [{ name: "connections", description: "x", run: () => {} }] }]));
    assert.deepEqual(namesOf(merged), ["connections", "meeting-times", "summarize"]);
  });
});

describe("filterCommands", () => {
  test("an empty query lists everything in order", () => {
    assert.deepEqual(namesOf(filterCommands(all, "")), namesOf(all));
  });

  test("exact name, then name prefix, then substring, then description", () => {
    const commands: SlashCommand[] = [
      { name: "time-off", description: "Plan leave", source: "skill" },
      { name: "meeting-times", description: "Find times", source: "skill" },
      { name: "agenda", description: "Draft a meeting agenda", source: "skill" },
      { name: "meet", description: "Exact", source: "skill" },
    ];
    assert.deepEqual(namesOf(filterCommands(commands, "meet")), ["meet", "meeting-times", "agenda"]);
    assert.deepEqual(namesOf(filterCommands(commands, "time")), ["time-off", "meeting-times"]);
  });

  test("an alias matches: /cl finds /new", () => {
    assert.deepEqual(namesOf(filterCommands(all, "cl")), ["new"]);
    assert.deepEqual(namesOf(filterCommands(all, "clear")), ["new"]);
  });

  test("case-insensitive, no match is empty", () => {
    assert.deepEqual(namesOf(filterCommands(all, "HELP")), ["help"]);
    assert.deepEqual(filterCommands(all, "zzz"), []);
  });
});

describe("parseCommand", () => {
  test("a leading name with and without arguments", () => {
    assert.deepEqual(parseCommand("/meeting-times Tokyo, Paris"), { name: "meeting-times", args: "Tokyo, Paris" });
    assert.deepEqual(parseCommand("/help"), { name: "help", args: "" });
    assert.deepEqual(parseCommand("/rename \n  Q3 plan  "), { name: "rename", args: "Q3 plan" });
  });

  test("not commands: paths, mid-message names, leading space, capitals", () => {
    assert.equal(parseCommand("/etc/hosts is missing"), null);
    assert.equal(parseCommand("/meeting-times/foo"), null);
    assert.equal(parseCommand("please run /help"), null);
    assert.equal(parseCommand(" /help"), null);
    assert.equal(parseCommand("/Help"), null);
    assert.equal(parseCommand("/"), null);
  });
});

describe("resolveSend", () => {
  test("a built-in runs with its arguments, through its alias too", () => {
    const calls: string[] = [];
    const ctx: CommandContext = {
      newThread: () => calls.push("new"),
      renameThread: (t) => calls.push(`rename:${t}`),
      deleteThread: () => calls.push("delete"),
      setTheme: (t) => calls.push(`theme:${t}`),
      openHelp: () => calls.push("help"),
    };
    for (const text of ["/clear", "/rename Q3 plan", "/theme DARK", "/theme", "/delete", "/help"]) {
      const r = resolveSend(all, text);
      assert.equal(r.kind, "run", text);
      if (r.kind === "run") r.command.run!(r.args, ctx);
    }
    assert.deepEqual(calls, ["new", "rename:Q3 plan", "theme:dark", "theme:undefined", "delete", "help"]);
  });

  test("a command that needs arguments and got none stays", () => {
    assert.equal(resolveSend(all, "/rename").kind, "incomplete");
    assert.equal(resolveSend(all, "/rename   ").kind, "incomplete");
  });

  test("skills, unknown names, paths and plain text are sent", () => {
    for (const text of ["/meeting-times Tokyo", "/nope", "/etc/hosts", "hello /help", ""]) {
      assert.equal(resolveSend(all, text).kind, "send", text);
    }
  });
});

describe("matchCommandTrigger", () => {
  test("open while the caret is in a leading /word", () => {
    assert.deepEqual(matchCommandTrigger("/", "/", 1), { query: "", offset: 0, endOffset: 1 });
    assert.deepEqual(matchCommandTrigger("/mee", "/", 4), { query: "mee", offset: 0, endOffset: 4 });
    // Caret mid-word: the whole word is replaced on pick.
    assert.deepEqual(matchCommandTrigger("/meeting", "/", 3), { query: "meeting", offset: 0, endOffset: 8 });
  });

  test("closed after the word, before the slash, or not at the start", () => {
    assert.equal(matchCommandTrigger("/new ", "/", 5), null);
    assert.equal(matchCommandTrigger("/new", "/", 0), null);
    assert.equal(matchCommandTrigger("see /new", "/", 8), null);
    assert.equal(matchCommandTrigger(" /new", "/", 5), null);
  });
});

describe("argumentHint", () => {
  test("shown right after a known command", () => {
    assert.equal(argumentHint(all, "/meeting-times"), "<cities>");
    assert.equal(argumentHint(all, "/meeting-times "), "<cities>");
    assert.equal(argumentHint(all, "/rename "), "<title>");
  });

  test("hidden once arguments start, or with no hint", () => {
    assert.equal(argumentHint(all, "/meeting-times T"), undefined);
    assert.equal(argumentHint(all, "/meeting-times  "), undefined);
    assert.equal(argumentHint(all, "/help "), undefined);
    assert.equal(argumentHint(all, "/nope "), undefined);
  });
});
