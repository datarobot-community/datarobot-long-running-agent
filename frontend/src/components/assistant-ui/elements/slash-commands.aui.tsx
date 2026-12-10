"use client";

/**
 * Slash commands in the composer: the `/` popover, the argument hint, running browser
 * commands on send, the /help and /delete dialogs, and the command chip on sent messages.
 *
 * The rules (registry, merge order, filtering, what send does) are plain functions in
 * `lib/commands.ts`. Every use of assistant-ui's trigger popover API, which is new and may
 * still change, is in this file, so an upgrade touches only it.
 */

import {
  ComposerPrimitive,
  useAui,
  useAuiState,
  type DirectiveFormatter,
  type TextMessagePartComponent,
  type TriggerAdapter,
  type TriggerItem,
} from "@assistant-ui/react";
import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useState,
  type ComponentProps,
  type FC,
  type PropsWithChildren,
  type SyntheticEvent,
} from "react";

import { useAgUiInterrupts } from "@assistant-ui/react-ag-ui";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { COMMANDS_CONFIG } from "@/lib/api";
import {
  argumentHint,
  builtinCommands,
  filterCommands,
  findCommand,
  matchCommandTrigger,
  mergeCommands,
  parseCommand,
  resolveSend,
  type CommandContext,
  type SlashCommand,
} from "@/lib/commands";
import { useTranslation } from "@/lib/i18n";
import { cn } from "@/lib/utils";
import { pluginSlashCommands } from "@/plugins";
import { useTheme } from "@/theme/theme-context";

type SlashCommandsValue = {
  commands: SlashCommand[];
  /** For the composer's onSubmit and the Send button's onClick: runs a browser command and
   * cancels the send, or leaves the event alone so the text is sent. */
  interceptSend: (event: SyntheticEvent) => void;
};

const SlashCommandsContext = createContext<SlashCommandsValue | null>(null);

const useSlashCommandsContext = () => {
  const value = useContext(SlashCommandsContext);
  if (!value) throw new Error("Use slash commands inside <SlashCommandComposerRoot>");
  return value;
};

/** The Send button's onClick (Enter goes through the composer root's onSubmit). */
export const useInterceptSend = () => useSlashCommandsContext().interceptSend;

function useCommands(): SlashCommand[] {
  const { t } = useTranslation();
  return useMemo(() => {
    const translate = (s: string) => t(s);
    return mergeCommands(COMMANDS_CONFIG, pluginSlashCommands(translate), builtinCommands(translate));
  }, [t]);
}

/** Thread actions the built-ins call. */
function useCommandContext(openHelp: () => void, askDelete: () => void): CommandContext {
  const aui = useAui();
  const { theme, setTheme } = useTheme();
  return useMemo(
    () => ({
      newThread: () => aui.threads.switchToNewThread(),
      renameThread: (title) => {
        // Deferred so a synchronous throw lands on the rejection path too.
        Promise.resolve()
          .then(() => aui.threads.item("main").rename(title))
          .catch((e) => console.error("Rename failed", e));
      },
      deleteThread: askDelete,
      setTheme: (next) => setTheme(next ?? (theme === "light" ? "dark" : "light")),
      openHelp,
    }),
    [aui, theme, setTheme, openHelp, askDelete],
  );
}

/**
 * `ComposerPrimitive.Root` with slash commands: the trigger popover root, send interception
 * on Enter, and the /help and /delete dialogs.
 */
export const SlashCommandComposerRoot: FC<ComponentProps<typeof ComposerPrimitive.Root>> = ({
  children,
  onSubmit,
  ...props
}) => {
  const aui = useAui();
  const commands = useCommands();
  const [helpOpen, setHelpOpen] = useState(false);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const openHelp = useCallback(() => setHelpOpen(true), []);
  const askDelete = useCallback(() => setDeleteOpen(true), []);
  const ctx = useCommandContext(openHelp, askDelete);

  // The AG-UI client refuses a run that leaves an interrupt unanswered, so the text stays put.
  const waiting = useAgUiInterrupts().length > 0;
  const interceptSend = useCallback(
    (event: SyntheticEvent) => {
      const result = resolveSend(commands, aui.composer.getState().text);
      if (result.kind === "send" && !waiting) return;
      event.preventDefault();
      if (result.kind === "run") {
        aui.composer.setText("");
        result.command.run!(result.args, ctx);
      }
    },
    [aui, commands, ctx, waiting],
  );

  const value = useMemo(() => ({ commands, interceptSend }), [commands, interceptSend]);

  return (
    <SlashCommandsContext.Provider value={value}>
      <ComposerPrimitive.Root
        {...props}
        onSubmit={(e) => {
          onSubmit?.(e);
          if (!e.defaultPrevented) interceptSend(e);
        }}
      >
        <ComposerPrimitive.TriggerPopoverRoot>{children}</ComposerPrimitive.TriggerPopoverRoot>
      </ComposerPrimitive.Root>
      <HelpDialog open={helpOpen} onOpenChange={setHelpOpen} commands={commands} />
      <DeleteThreadDialog open={deleteOpen} onOpenChange={setDeleteOpen} />
    </SlashCommandsContext.Provider>
  );
};

// Picking a command puts plain `/name ` in the composer (no directive markup), so what is
// sent is what the user sees and the server's leading-command rule applies.
const FORMATTER: DirectiveFormatter = {
  serialize: (item) => `/${item.id}`,
  parse: (text) => [{ kind: "text", text }],
};

const toItem = (command: SlashCommand): TriggerItem => ({
  id: command.name,
  type: command.source,
  label: `/${command.name}`,
  description: command.description,
  metadata: { argumentHint: command.argumentHint ?? null, aliases: [...(command.aliases ?? [])] },
});

/** The `/` popover: open while the caret is in a `/word` at the start of the composer. */
export const SlashCommandPopover: FC = () => {
  const { t } = useTranslation();
  const { commands, interceptSend } = useSlashCommandsContext();

  const adapter = useMemo<TriggerAdapter>(
    () => ({
      categories: () => [],
      categoryItems: () => [],
      search: (query) => filterCommands(commands, query).map(toItem),
    }),
    [commands],
  );

  // A browser command that takes no arguments runs as soon as it is picked.
  const onInserted = useCallback(
    (item: TriggerItem) => {
      const command = findCommand(commands, item.id);
      if (!command?.run || command.argumentHint) return;
      interceptSend({ preventDefault: () => {} } as SyntheticEvent);
    },
    [commands, interceptSend],
  );

  return (
    <ComposerPrimitive.TriggerPopover
      char="/"
      matcher={matchCommandTrigger}
      adapter={adapter}
      aria-label={t("Commands")}
      data-slot="aui_slash-command-popover"
      className="bg-popover text-popover-foreground absolute start-0 bottom-full z-20 mb-2 max-h-72 w-full overflow-y-auto rounded-xl border p-1 shadow-md"
    >
      <ComposerPrimitive.TriggerPopover.Directive formatter={FORMATTER} onInserted={onInserted} />
      <ComposerPrimitive.TriggerPopoverItems aria-label={t("Commands")}>
        {(items) =>
          items.length === 0 ? (
            <div className="text-muted-foreground px-2 py-1.5 text-sm">{t("No matching commands")}</div>
          ) : (
            items.map((item, index) => (
              <ComposerPrimitive.TriggerPopoverItem
                key={item.id}
                item={item}
                index={index}
                className="data-[highlighted]:bg-accent hover:bg-accent/60 flex w-full items-baseline gap-2 rounded-lg px-2 py-1.5 text-start text-sm"
              >
                <span className="font-mono font-medium">{item.label}</span>
                {typeof item.metadata?.argumentHint === "string" && (
                  <span className="text-muted-foreground font-mono text-xs">{item.metadata.argumentHint}</span>
                )}
                <span className="text-muted-foreground ms-auto truncate ps-4">{item.description}</span>
              </ComposerPrimitive.TriggerPopoverItem>
            ))
          )
        }
      </ComposerPrimitive.TriggerPopoverItems>
    </ComposerPrimitive.TriggerPopover>
  );
};

/**
 * Ghost text after a picked command, e.g. `/meeting-times <cities>`. Render it right after
 * the composer input, inside a `relative` box, with the input's padding and type styles.
 */
export const SlashCommandHint: FC<{ className?: string }> = ({ className }) => {
  const { commands } = useSlashCommandsContext();
  const text = useAuiState((s) => s.composer.text);
  const hint = argumentHint(commands, text);
  if (!hint) return null;
  return (
    <div aria-hidden className={cn("pointer-events-none absolute inset-0 overflow-hidden whitespace-pre-wrap", className)}>
      <span className="invisible">{text}</span>
      <span className="text-muted-foreground/60">{text.endsWith(" ") ? hint : ` ${hint}`}</span>
    </div>
  );
};

const HelpDialog: FC<{ open: boolean; onOpenChange: (open: boolean) => void; commands: SlashCommand[] }> = ({
  open,
  onOpenChange,
  commands,
}) => {
  const { t } = useTranslation();
  const sections = [
    { title: t("Commands"), items: commands.filter((c) => c.source !== "skill") },
    { title: t("Skills"), items: commands.filter((c) => c.source === "skill") },
  ].filter((s) => s.items.length > 0);
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{t("Slash commands")}</DialogTitle>
          <DialogDescription>{t("Type / at the start of a message to pick one.")}</DialogDescription>
        </DialogHeader>
        <div className="max-h-[60vh] space-y-4 overflow-y-auto">
          {sections.map((section) => (
            <section key={section.title}>
              <h3 className="text-muted-foreground mb-1 text-xs font-semibold uppercase">{section.title}</h3>
              <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
                {section.items.map((c) => (
                  <HelpRow key={c.name} command={c} />
                ))}
              </dl>
            </section>
          ))}
        </div>
      </DialogContent>
    </Dialog>
  );
};

const HelpRow: FC<{ command: SlashCommand }> = ({ command }) => {
  const { t } = useTranslation();
  return (
    <>
      <dt className="font-mono">
        /{command.name}
        {command.argumentHint && <span className="text-muted-foreground"> {command.argumentHint}</span>}
      </dt>
      <dd className="text-muted-foreground">
        {command.description}
        {command.aliases?.length ? (
          <span> ({t("also")} {command.aliases.map((a) => `/${a}`).join(", ")})</span>
        ) : null}
      </dd>
    </>
  );
};

/** Asks before deleting `threadId`, or the open chat when it is not given. */
export const DeleteThreadDialog: FC<{ open: boolean; onOpenChange: (open: boolean) => void; threadId?: string }> = ({
  open,
  onOpenChange,
  threadId,
}) => {
  const { t } = useTranslation();
  const aui = useAui();
  const confirm = () => {
    onOpenChange(false);
    const { mainThreadId, threadIds } = aui.threads.getState();
    const id = threadId ?? mainThreadId;
    if (id === mainThreadId) aui.threads.switchToNewThread();
    // A chat with no saved messages has nothing to delete on the server.
    if (!threadIds.includes(id)) return;
    Promise.resolve()
      .then(() => aui.threads.item({ id }).delete())
      .catch((e) => console.error("Delete failed", e));
  };
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{t("Delete this chat?")}</DialogTitle>
          <DialogDescription>{t("Its messages are deleted for good.")}</DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            {t("Cancel")}
          </Button>
          <Button variant="destructive" onClick={confirm} autoFocus>
            {t("Delete")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
};

/** Skill names a sent message can start with (built-ins and plugin commands are never sent). */
const SKILL_NAMES = new Set((COMMANDS_CONFIG?.skills ?? []).map((s) => s.name));

/** User message text with a leading skill command shown as a chip. */
export const UserTextWithCommand: TextMessagePartComponent = ({ text: raw }) => {
  const text = raw.trim(); // pre-line would show a trailing newline as an empty line
  const parsed = parseCommand(text);
  const isSkill = parsed !== null && SKILL_NAMES.has(parsed.name);
  return (
    <p style={{ whiteSpace: "pre-line" }}>
      {isSkill ? (
        <>
          <span
            data-slot="aui_user-message-command"
            className="bg-primary/10 text-primary me-1 rounded-md px-1.5 py-0.5 font-mono text-sm"
          >
            /{parsed.name}
          </span>
          {text.slice(parsed.name.length + 1).replace(/^\s+/, "")}
        </>
      ) : (
        text
      )}
    </p>
  );
};

/** Children wrapper for the composer input so the hint can overlay it. */
export const SlashCommandInputBox: FC<PropsWithChildren> = ({ children }) => (
  <div className="relative">{children}</div>
);
