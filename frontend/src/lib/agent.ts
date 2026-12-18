import {
  HttpAgent,
  runHttpRequest,
  transformHttpEventStream,
} from "@ag-ui/client";
import type { BaseEvent, RunAgentInput } from "@ag-ui/core";
import { defer, finalize, firstValueFrom, retry, throwError, timer, type Observable } from "rxjs";
import { create } from "zustand";
import { AGENT_URL, BASE_PATH, api } from "./api.ts";
import { dropPinnedSkillMessages } from "./pinned-skills.ts";
import { trackMemoryRecall } from "./memory-recall.ts";
import { resumable } from "./resumable.ts";
import { dropSubagentSnapshotMessages } from "./subagents.ts";
import { trackToolProgress } from "./tool-progress.ts";

// Tries again, a second apart, for a start refused as busy (409), its thread's run still stopping
// (a stop through the run record lands at the run's next heartbeat, every 5 seconds), and for a
// stop naming its run that finds none (404) before the server has recorded it.
const BUSY_TRIES = 10;
const retryOn = (status: number) => (error: { status?: number }) =>
  error?.status === status ? timer(1000) : throwError(() => error);

/** True from a dropped run stream until its next event (see `resumable`). */
export const useConnection = create(() => ({ reconnecting: false }));

/** An HttpAgent that can attach to its thread's latest run, so the runtime can follow a run
 * again after the user left the thread or reloaded the page, and that continues a run whose
 * stream dropped (see `resumable`). */
class RecipeAgent extends HttpAgent {
  /** The run this agent started and follows, for a stop to name. None for a run it attached to
   * (`connect`) or follows again after a drop (the thread's latest run), and none once the
   * stream ends. */
  runId?: string;

  /** Stop the run this agent started, by its id so no newer run stops, else the thread's run.
   * Only a stop naming its run is sent again: without one, a newer run would take the stop. */
  stop(): Promise<unknown> {
    const { threadId, runId } = this;
    return firstValueFrom(
      defer(() => api.cancelRun(threadId, runId)).pipe(
        retry({ count: runId ? BUSY_TRIES : 0, delay: retryOn(404) }),
      ),
    );
  }

  private events(threadId: string, after: number): Observable<BaseEvent> {
    const url = `${BASE_PATH}/api/threads/${threadId}/run/events?after=${after}`;
    const init = {
      headers: { Accept: "text/event-stream" },
      signal: this.abortController.signal,
    };
    return transformHttpEventStream(
      runHttpRequest(() => this.fetch(url, init)),
    );
  }

  private resumed(
    input: RunAgentInput,
    start: () => Observable<BaseEvent>,
  ): Observable<BaseEvent> {
    const aborted = () => this.abortController.signal.aborted;
    const resume = (after: number) => {
      this.forget(input.runId);
      return this.events(input.threadId, after);
    };
    return resumable(start, resume, aborted, 1000, (reconnecting) =>
      useConnection.setState({ reconnecting }),
    ).pipe(finalize(() => this.forget(input.runId)));
  }

  private forget(runId: string) {
    if (this.runId === runId) this.runId = undefined; // a newer run keeps its own
  }

  run(input: RunAgentInput): Observable<BaseEvent> {
    this.runId = input.runId;
    const signal = this.abortController.signal; // this run's: a new send swaps in its own
    const start = defer(() => {
      signal.throwIfAborted(); // stopped while it waited to try again
      return super.run(input);
    }).pipe(
      retry({ count: BUSY_TRIES, delay: retryOn(409) }),
    );
    return this.resumed(input, () => start);
  }

  protected connect(input: RunAgentInput): Observable<BaseEvent> {
    this.runId = undefined;
    return this.resumed(input, () => this.events(input.threadId, 0));
  }
}

// The page's one agent. Its threadId follows the selected thread; the runtime reads
// `agent.threadId` for every run it starts. It also remembers the last run's pending
// interrupts and refuses a run that doesn't answer them, so a thread switch clears them (App.tsx).
// Subagent messages arrive nested from the live events; drop their flat snapshot copies.
// A skill command's pinned SKILL.md is for the model, not the transcript.
export const agent = new RecipeAgent({ url: AGENT_URL }).use(
  dropSubagentSnapshotMessages,
  dropPinnedSkillMessages,
  trackToolProgress,
  trackMemoryRecall,
);
