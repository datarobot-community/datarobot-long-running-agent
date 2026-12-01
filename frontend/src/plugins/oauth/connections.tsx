import { useCallback, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { useTranslation } from "@/lib/i18n";
import { oauthApi, type OAuthProviderStatus } from "./api";
import { OPEN_CONNECTIONS_EVENT, oauthEnabled } from "./commands";
import { connectProvider, onOAuthResult } from "./popup";

function useConnections(enabled: boolean) {
  const [providers, setProviders] = useState<OAuthProviderStatus[]>([]);
  const [error, setError] = useState<string | null>(null);
  const refresh = useCallback(() => {
    oauthApi
      .providers()
      .then(setProviders)
      .catch((e: unknown) => console.error("Failed to load connections", e));
  }, []);
  useEffect(() => {
    if (!enabled) return;
    refresh();
    return onOAuthResult(refresh);
  }, [enabled, refresh]);

  const failed = (e: unknown) => setError(e instanceof Error ? e.message : String(e));
  const connect = (name: string) => {
    setError(null);
    connectProvider(name).then(refresh).catch(failed);
  };
  const disconnect = (name: string) => {
    setError(null);
    oauthApi.disconnect(name).then(refresh).catch(failed);
  };
  return { providers, error, refresh, connect, disconnect };
}

type Connections = ReturnType<typeof useConnections>;

function ProviderRows({ providers, error, connect, disconnect }: Connections) {
  const { t } = useTranslation();
  return (
    <>
      {providers.map((p) => (
        <div key={p.name} className="flex items-center justify-between gap-2 py-1 text-xs">
          <div className="min-w-0">
            <div className="truncate">{p.display_name}</div>
            <div className="text-muted-foreground truncate">
              {p.connected ? (p.account ?? t("Connected")) : t("Not connected")}
            </div>
          </div>
          {p.connected ? (
            <Button size="sm" variant="ghost" onClick={() => disconnect(p.name)}>
              {t("Disconnect")}
            </Button>
          ) : (
            <Button size="sm" variant="secondary" onClick={() => connect(p.name)}>
              {t("Connect")}
            </Button>
          )}
        </div>
      ))}
      {error && <div className="text-destructive pt-1 text-xs">{error}</div>}
    </>
  );
}

/** Sidebar panel: the user's OAuth connections, with Connect / Disconnect. Also the dialog
 * `/connections` opens. */
export function OAuthConnections() {
  const { t } = useTranslation();
  const enabled = oauthEnabled();
  const connections = useConnections(enabled);
  const [dialogOpen, setDialogOpen] = useState(false);
  const { refresh } = connections;
  useEffect(() => {
    if (!enabled) return;
    const open = () => {
      refresh();
      setDialogOpen(true);
    };
    window.addEventListener(OPEN_CONNECTIONS_EVENT, open);
    return () => window.removeEventListener(OPEN_CONNECTIONS_EVENT, open);
  }, [enabled, refresh]);
  if (!enabled) return null;

  return (
    <>
      {connections.providers.length > 0 && (
        <div className="border-t px-3 py-2">
          <div className="text-muted-foreground pb-1 text-xs font-medium">{t("Connections")}</div>
          <ProviderRows {...connections} />
        </div>
      )}
      <Dialog open={dialogOpen} onOpenChange={setDialogOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>{t("Connections")}</DialogTitle>
            <DialogDescription>{t("Accounts the agent can use on your behalf.")}</DialogDescription>
          </DialogHeader>
          {connections.providers.length > 0 ? (
            <ProviderRows {...connections} />
          ) : (
            <div className="text-muted-foreground text-sm">{t("No accounts to connect.")}</div>
          )}
        </DialogContent>
      </Dialog>
    </>
  );
}
