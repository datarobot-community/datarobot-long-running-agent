import type { FrontendPlugin } from "@/plugins";
import { oauthEnabled, openConnections } from "./commands";
import { OAuthConnections } from "./connections";
import { acquireOAuth } from "./popup";

/** The browser half of plugins/oauth/: the `oauth` credential acquirer, a
 * connections panel, and `/connections` to open it as a dialog. */
export const oauthPlugin: FrontendPlugin = {
  name: "oauth",
  credentialAcquirers: { oauth: acquireOAuth },
  sidebarPanels: [OAuthConnections],
  // Listed only when the backend plugin is configured; the panel that opens is mounted then too.
  slashCommands: oauthEnabled()
    ? [{ name: "connections", description: "Manage your connected accounts", run: () => openConnections() }]
    : [],
};
