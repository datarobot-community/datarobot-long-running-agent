import { pluginConfig } from "@/lib/api";

/** Whether the backend OAuth plugin is configured (it sends a client config). */
export const oauthEnabled = () => pluginConfig("oauth") !== undefined;

// `/connections` asks the mounted connections panel to open its dialog. The sidebar is hidden
// on narrow screens, so the dialog (a portal) is how the command works everywhere.
export const OPEN_CONNECTIONS_EVENT = "oauth:open-connections";
export const openConnections = () => window.dispatchEvent(new Event(OPEN_CONNECTIONS_EVENT));
