/**
 * Slash commands: the registry the composer's `/` popover lists, and the rules for what a
 * leading `/name` does on send.
 *
 * - Skill commands come from the server (`window.__APP_CONFIG__.commands.skills`). They are
 *   sent as typed; the server pins the skill (`backend/loader.py`).
 * - Built-ins and plugin commands run in the browser and are never sent. `slash_builtins` in
 *   workflow.yaml (passed through `__APP_CONFIG__.commands.builtins`) picks which built-ins
 *   are on.
 * - Precedence: built-ins, then plugin commands, then skills. A name (or alias) taken by an
 *   earlier source hides the later command; the server already drops skills shadowed by a
 *   built-in, with a warning.
 *
 * Pure functions (no imports), tested in `commands.test.ts` (`npm test`). The assistant-ui
 * wiring lives in `components/assistant-ui/elements/slash-commands.aui.tsx`.
 */

export type CommandSource = "builtin" | "plugin" | "skill";

/** What a browser-run command can do; provided by the composer. */
export type CommandContext = {
  newThread(): void;
  renameThread(title: string): void;
  /** Asks for confirmation first. */
  deleteThread(): void;
  /** No argument toggles. */
  setTheme(theme?: "light" | "dark"): void;
  openHelp(): void;
};

export type SlashCommand = {
  /** Lowercase letters, digits and hyphens, as the server matches skill names. */
  name: string;
  aliases?: readonly string[];
  description: string;
  /** Shown after the command once picked, e.g. `<title>`. */
  argumentHint?: string;
  /** The command does nothing without arguments: on send, an empty one stays in the composer. */
  requiresArgs?: boolean;
  source: CommandSource;
  /** Browser-run commands (built-ins, plugins). Skill commands have none: they are sent. */
  run?: (args: string, ctx: CommandContext) => void;
};

/** A command a frontend plugin contributes (`FrontendPlugin.slashCommands`). It runs in the
 * browser; write the description and argument hint in English, they go through `t()`. */
export type PluginSlashCommand = Omit<SlashCommand, "source" | "run"> & { run: NonNullable<SlashCommand["run"]> };

export type SkillCommandConfig = { name: string; description: string; argumentHint?: string | null };
/** `window.__APP_CONFIG__.commands`. */
export type CommandsConfig = { skills?: SkillCommandConfig[]; builtins?: "all" | "none" | string[] };

type Translate = (text: string) => string;

/** The built-in commands, descriptions through `t` (keep the names in step with
 * `BUILTIN_COMMANDS` in `backend/server/commands.py`). */
export function builtinCommands(t: Translate = (s) => s): SlashCommand[] {
  return [
    {
      name: "new",
      aliases: ["clear"],
      description: t("Start a new chat"),
      source: "builtin",
      run: (_args, ctx) => ctx.newThread(),
    },
    {
      name: "rename",
      description: t("Rename this chat"),
      argumentHint: t("<title>"),
      requiresArgs: true,
      source: "builtin",
      run: (args, ctx) => ctx.renameThread(args),
    },
    {
      name: "delete",
      description: t("Delete this chat"),
      source: "builtin",
      run: (_args, ctx) => ctx.deleteThread(),
    },
    {
      name: "theme",
      description: t("Switch between light and dark"),
      argumentHint: "[light|dark]",
      source: "builtin",
      run: (args, ctx) => {
        const theme = args.trim().toLowerCase();
        ctx.setTheme(theme === "light" || theme === "dark" ? theme : undefined);
      },
    },
    {
      name: "help",
      description: t("List the commands"),
      source: "builtin",
      run: (_args, ctx) => ctx.openHelp(),
    },
  ];
}

/** The plugins' commands, in plugin order, tagged `plugin`, with descriptions and hints through `t`. */
export function pluginCommands(
  plugins: readonly { slashCommands?: readonly PluginSlashCommand[] }[],
  t: Translate = (s) => s,
): SlashCommand[] {
  return plugins.flatMap((p) =>
    (p.slashCommands ?? []).map((c) => ({
      ...c,
      description: t(c.description),
      ...(c.argumentHint ? { argumentHint: t(c.argumentHint) } : {}),
      source: "plugin" as const,
    })),
  );
}

const names = (c: SlashCommand) => [c.name, ...(c.aliases ?? [])];

/**
 * Built-ins (filtered by the config's `builtins`), then plugin commands, then skills, each
 * dropped if an earlier one already took its name or one of its aliases.
 */
export function mergeCommands(
  config: CommandsConfig | undefined,
  plugin: readonly SlashCommand[] = [],
  builtins: readonly SlashCommand[] = builtinCommands(),
): SlashCommand[] {
  const keep = config?.builtins ?? "all";
  const enabled = builtins.filter((c) => keep === "all" || (keep !== "none" && keep.includes(c.name)));
  const skills: SlashCommand[] = (config?.skills ?? []).map((s) => ({
    name: s.name,
    description: s.description,
    ...(s.argumentHint ? { argumentHint: s.argumentHint } : {}),
    source: "skill",
  }));

  const taken = new Set<string>();
  const merged: SlashCommand[] = [];
  for (const command of [...enabled, ...plugin, ...skills]) {
    if (names(command).some((n) => taken.has(n))) continue;
    names(command).forEach((n) => taken.add(n));
    merged.push(command);
  }
  return merged;
}

/** The command a name or alias refers to. */
export function findCommand(commands: readonly SlashCommand[], name: string): SlashCommand | undefined {
  return commands.find((c) => names(c).includes(name));
}

/**
 * Commands for the popover query (the text after `/`), best match first: an exact name or
 * alias, then a name prefix, an alias prefix, a name substring, a description substring.
 * Ties keep registry order. An empty query lists everything.
 */
export function filterCommands(commands: readonly SlashCommand[], query: string): SlashCommand[] {
  const q = query.trim().toLowerCase();
  if (!q) return [...commands];
  const rank = (c: SlashCommand): number => {
    const aliases = c.aliases ?? [];
    if (c.name === q || aliases.includes(q)) return 0;
    if (c.name.startsWith(q)) return 1;
    if (aliases.some((a) => a.startsWith(q))) return 2;
    if (c.name.includes(q)) return 3;
    if (c.description.toLowerCase().includes(q)) return 4;
    return -1;
  };
  return commands
    .map((command, index) => ({ command, index, rank: rank(command) }))
    .filter((r) => r.rank >= 0)
    .sort((a, b) => a.rank - b.rank || a.index - b.index)
    .map((r) => r.command);
}

// Same rule as the server's `_SKILL_COMMAND`: `/name` at the very start, then whitespace or
// the end. `/etc/hosts` and ` /help` are not commands.
const LEADING_COMMAND = /^\/([a-z0-9-]{1,64})(?=\s|$)/;

/** The leading `/name` of a message and the text after it, or null. */
export function parseCommand(text: string): { name: string; args: string } | null {
  const match = LEADING_COMMAND.exec(text);
  if (!match) return null;
  return { name: match[1]!, args: text.slice(match[0].length).trim() };
}

/**
 * What send should do with the composer text: run a browser command, leave the text in the
 * composer (a command that needs arguments got none), or send it (skills, unknown names,
 * anything else).
 */
export function resolveSend(
  commands: readonly SlashCommand[],
  text: string,
): { kind: "run"; command: SlashCommand; args: string } | { kind: "incomplete"; command: SlashCommand } | { kind: "send" } {
  const parsed = parseCommand(text);
  const command = parsed && findCommand(commands, parsed.name);
  if (!parsed || !command?.run) return { kind: "send" };
  if (command.requiresArgs && !parsed.args) return { kind: "incomplete", command };
  return { kind: "run", command, args: parsed.args };
}

/**
 * Where the `/` popover is open: only while the caret is inside a `/word` at the very start
 * of the composer. `endOffset` covers the whole word, so picking a command replaces it.
 * Same shape as assistant-ui's `TriggerMatcher`.
 */
export function matchCommandTrigger(
  text: string,
  triggerChar: string,
  cursorPosition: number,
): { query: string; offset: number; endOffset: number } | null {
  if (!text.startsWith(triggerChar)) return null;
  const word = /^\S*/.exec(text)![0];
  if (cursorPosition < triggerChar.length || cursorPosition > word.length) return null;
  return { query: word.slice(triggerChar.length), offset: 0, endOffset: word.length };
}

/** The argument hint to show after the composer text: only while it is exactly a known
 * `/name`, optionally followed by one space. */
export function argumentHint(commands: readonly SlashCommand[], text: string): string | undefined {
  const match = /^\/([a-z0-9-]{1,64}) ?$/.exec(text);
  if (!match) return undefined;
  return findCommand(commands, match[1]!)?.argumentHint;
}
