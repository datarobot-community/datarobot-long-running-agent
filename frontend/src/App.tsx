import { useCallback, useEffect, useRef, useState } from "react";
import { AssistantRuntimeProvider, useAuiState } from "@assistant-ui/react";
import { useAgUiRuntime } from "@assistant-ui/react-ag-ui";
import type { ReadonlyJSONValue } from "assistant-stream/utils";
import { Thread } from "@/components/assistant-ui/elements/thread.aui";
import { ThreadList } from "@/components/assistant-ui/elements/thread-list.aui";
import { InterruptPanel } from "@/components/interrupt-panel";
import { LogoLoader } from "@/components/logo-loader";
import { SubagentGroup } from "@/components/subagent-group";
import { TooltipProvider } from "@/components/ui/tooltip";
import { Toaster } from "@/components/ui/sonner";
import { toast } from "sonner";
import { agent, useConnection } from "@/lib/agent";
import { api, type ThreadSummary } from "@/lib/api";
import { APP_NAME } from "@/branding";
import { ScrollArea } from '@/components/ui/scroll-area';
import { ThemeToggle } from '@/components/block/theme-toggle';
import { toThreadMessages } from "@/lib/history";
import { showThread, threadFromHash } from "@/lib/route";
import { SIDEBAR_PANELS } from "@/plugins";

const THREAD_COMPONENTS = { TaskGroup: SubagentGroup };
// Run statuses whose thread opens by streaming the run: live, or what was seen before it stopped.
const REPLAYED = new Set(["running", "interrupted", "stale"]);

/** Lists a new thread as soon as its first run starts, and refreshes the list when a run ends. */
function SyncThreadList({ onStart, onIdle }: { onStart: (title: string) => void; onIdle: () => void }) {
  const isRunning = useAuiState((s) => s.thread.isRunning);
  const title = useAuiState((s) => {
    const part = s.thread.messages[0]?.content.find((p) => p.type === "text");
    return part?.type === "text" ? part.text : "";
  });
  useEffect(() => {
    if (isRunning) onStart(title);
    else onIdle();
  }, [isRunning, onStart, onIdle, title]);
  return null;
}

/** Shown while a dropped run stream is being continued. */
function Reconnecting() {
  const reconnecting = useConnection((s) => s.reconnecting);
  if (!reconnecting) return null;
  return (
    <div role="status" className="text-muted-foreground border-b px-4 py-2 text-center text-sm">
      Connection lost. Reconnecting…
    </div>
  );
}

/** The signed-in user; where the identity came from is in the tooltip, for developers. */
function Identity() {
  const [identity, setIdentity] = useState({ label: "", source: "" });
  useEffect(() => {
    api
      .whoami()
      .then((w) =>
        setIdentity({
          label: w.user,
          source: w.source_header ? `${w.user} (via ${w.source_header})` : `${w.user} (no identity header)`,
        }),
      )
      .catch(() => setIdentity({ label: "unknown user", source: "whoami failed" }));
  }, []);
  return (
    <div className="text-muted-foreground truncate px-3 py-2 text-xs" title={identity.source || undefined}>
      {identity.label}
    </div>
  );
}

export default function App() {
  const [threadId, setThreadId] = useState<string>(() => crypto.randomUUID());
  // The thread whose history is being fetched; the URL's thread on load.
  const [opening, setOpening] = useState<string | null>(() => threadFromHash(window.location.hash));
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [threadsLoading, setThreadsLoading] = useState(true);
  useEffect(() => {
    agent.threadId = threadId;
  }, [threadId]);

  // The thread the URL shows; null on the home page, where a new thread has no URL yet.
  const routed = useRef<string | null>(null);
  const route = useCallback((id: string | null) => {
    routed.current = id;
    showThread(id);
  }, []);

  const refreshThreads = useCallback(() => {
    api
      .listThreads()
      .then(setThreads)
      .catch((e) => console.error("Failed to list threads", e))
      .finally(() => setThreadsLoading(false));
  }, []);
  useEffect(refreshThreads, [refreshThreads]);
  const listRunningThread = useCallback((title: string) => {
    const id = agent.threadId;
    route(id);
    setThreads((ts) =>
      ts.some((t) => t.thread_id === id)
        ? ts
        : [{ thread_id: id, title: title || "New chat", updated_at: new Date().toISOString(), pending_interrupt: false }, ...ts],
    );
  }, [route]);

  const runtime = useAgUiRuntime({
    agent,
    // The server owns history (LangGraph checkpoints), so resume requests only need the
    // interrupt responses, not a re-sent transcript.
    resumeTranscript: "appended",
    onError: (e) => console.error("Agent run failed", e),
    adapters: {
      threadList: {
        threadId,
        isLoading: threadsLoading,
        threads: threads.map((t) => ({ status: "regular" as const, id: t.thread_id, title: t.title })),
        // The server creates a thread when its first run starts; SyncThreadList lists it then.
        onSwitchToNewThread: () => {
          const id = crypto.randomUUID();
          agent.threadId = id;
          agent.pendingInterrupts = [];
          setThreadId(id);
          route(null);
        },
        onSwitchToThread: async (id) => {
          agent.threadId = id;
          agent.pendingInterrupts = [];
          setThreadId(id);
          route(id);
          setOpening(id);
          const [history, run] = await Promise.all([api.history(id), api.run(id).catch(() => null)]).finally(() =>
            setOpening((current) => (current === id ? null : current)),
          );
          return {
            messages: toThreadMessages(history),
            ...(history.state ? { state: history.state as ReadonlyJSONValue } : {}),
            // A run still going is followed again through agent.connect (lib/agent.ts). One that
            // a restart cut short is replayed the same way: its stream ends with the reason.
            ...(run && REPLAYED.has(run.status) ? { unstable_resume: true } : {}),
          };
        },
        onRename: async (id, title) => {
          await api.rename(id, title);
          refreshThreads();
        },
        onDelete: async (id) => {
          try {
            await api.remove(id);
            refreshThreads();
            toast.success("Chat deleted");
          } catch (e) {
            console.error("Failed to delete thread", e);
            toast.error("Failed to delete chat");
            throw e;
          }
        },
      },
    },
  });

  // Open the thread the URL names: on load, and on Back and Forward.
  useEffect(() => {
    const open = () => {
      const id = threadFromHash(window.location.hash);
      if (id === routed.current) return;
      routed.current = id;
      void (id ? runtime.threads.switchToThread(id) : runtime.threads.switchToNewThread());
    };
    open();
    window.addEventListener("popstate", open);
    return () => window.removeEventListener("popstate", open);
  }, [runtime]);

  return (
    <TooltipProvider>
      <AssistantRuntimeProvider runtime={runtime}>
        <SyncThreadList onStart={listRunningThread} onIdle={refreshThreads} />
        <div className="flex h-dvh">
          <aside className="bg-sidebar hidden w-[424px] shrink-0 flex-col border-r md:flex">
            <div className="flex items-center justify-between px-3 pt-4 pb-2">
              {/* Brand rules: the symbol at 30px or more, with half its size clear around it. */}
              <a
                href="./"
                className="flex min-w-0 items-center gap-4 text-sm font-semibold"
                onClick={(e) => {
                  e.preventDefault();
                  void runtime.threads.switchToNewThread();
                }}
              >
                <img src={`${import.meta.env.BASE_URL}logo.png`} alt="DataRobot" className="size-[30px] shrink-0" />
                <span className="truncate">{APP_NAME}</span>
              </a>
              <ThemeToggle />
            </div>
            <ScrollArea className="min-h-0 flex-1 px-2">
              <ThreadList />
            </ScrollArea>
            {SIDEBAR_PANELS.map((Panel, i) => (
              <Panel key={i} />
            ))}
            <Identity />
          </aside>
          <main className="flex min-w-0 flex-1 flex-col">
            <Reconnecting />
            <InterruptPanel />
            <div className="relative min-h-0 flex-1">
              {opening && (
                <div className="bg-background absolute inset-0 z-10 grid place-items-center">
                  <LogoLoader className="text-accent size-12" />
                </div>
              )}
              {/* Attributed subagent runs (the `task` tool's nested messages) render as blocks. */}
              <Thread components={THREAD_COMPONENTS} />
            </div>
          </main>
        </div>
        <Toaster />
      </AssistantRuntimeProvider>
    </TooltipProvider>
  );
}
