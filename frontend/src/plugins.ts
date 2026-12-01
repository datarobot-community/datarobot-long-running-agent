import type { ComponentType } from "react";
import { ApprovalRenderer } from "@/components/approval-panel";
import { type CredentialAcquirer, credentialRequiredRenderer } from "@/components/credential-required";
import { pluginCommands, type PluginSlashCommand, type SlashCommand } from "@/lib/commands";
import type { InterruptRendererProps } from "@/lib/interrupts";
import { a2aPlugin } from "@/plugins/a2a";
import { oauthPlugin } from "@/plugins/oauth";

/**
 * The browser half of a backend plugin (`plugins/<name>/`). Server-side values for it
 * arrive in `pluginConfig(name)`.
 */
export type FrontendPlugin = {
  name: string;
  /** Renderers by AG-UI interrupt `reason`, for the interrupts the plugin raises. */
  interruptRenderers?: Record<string, ComponentType<InterruptRendererProps>>;
  /** How to get a credential, by `credential_required` `acquire.method` (e.g. `oauth`). */
  credentialAcquirers?: Record<string, CredentialAcquirer>;
  /** Panels shown in the sidebar above the identity line (no props; e.g. connected accounts). */
  sidebarPanels?: ComponentType[];
  /**
   * Slash commands the plugin adds to the composer's `/` list (e.g. the OAuth plugin's
   * `/connections`). They run in the browser and are never sent. Built-ins win a name clash,
   * and plugin commands win over skills (`lib/commands.ts`).
   */
  slashCommands?: PluginSlashCommand[];
};

/**
 * Compiled-in browser halves. Each does nothing unless its backend plugin is loaded (the `PLUGINS`
 * env var) and configured: it acts only on what that plugin serves or raises.
 */
export const PLUGINS: FrontendPlugin[] = [oauthPlugin, a2aPlugin];

export const SIDEBAR_PANELS: ComponentType[] = PLUGINS.flatMap((p) => p.sidebarPanels ?? []);

/** Plugin slash commands, untranslated; the composer passes its `t` (`pluginCommands`). */
export const pluginSlashCommands = (t?: (text: string) => string): SlashCommand[] => pluginCommands(PLUGINS, t);

export const CREDENTIAL_ACQUIRERS: Record<string, CredentialAcquirer> = Object.assign(
  {},
  ...PLUGINS.map((p) => p.credentialAcquirers ?? {}),
);

/**
 * Interrupt renderers by reason. The backend raises `interrupt({"reason": ...})` (or maps a
 * LangGraph interrupt with an InterruptHandler); reasons without a renderer get a generic
 * Continue/Cancel prompt.
 */
export const INTERRUPT_RENDERERS: Record<string, ComponentType<InterruptRendererProps>> = Object.assign(
  { tool_approval: ApprovalRenderer, credential_required: credentialRequiredRenderer(CREDENTIAL_ACQUIRERS) },
  ...PLUGINS.map((p) => p.interruptRenderers ?? {}),
);
