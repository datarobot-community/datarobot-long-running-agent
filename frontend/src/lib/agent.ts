import {
  HttpAgent,
  runHttpRequest,
  transformHttpEventStream,
} from "@ag-ui/client";
import type { BaseEvent, RunAgentInput } from "@ag-ui/core";
import type { Observable } from "rxjs";
import { create } from "zustand";
import { AGENT_URL, BASE_PATH } from "./api";
import { dropPinnedSkillMessages } from "./pinned-skills";
import { trackMemoryRecall } from "./memory-recall";
import { resumable } from "./resumable";
import { dropSubagentSnapshotMessages } from "./subagents";
import { trackToolProgress } from "./tool-progress";

/** True from a dropped run stream until its next event (see `resumable`). */
export const useConnection = create(() => ({ reconnecting: false }));

/** An HttpAgent that can attach to its thread's latest run, so the runtime can follow a run
 * again after the user left the thread or reloaded the page, and that continues a run whose
 * stream dropped (see `resumable`). */
class RecipeAgent extends HttpAgent {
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
    const resume = (after: number) => this.events(input.threadId, after);
    return resumable(start, resume, aborted, 1000, (reconnecting) =>
      useConnection.setState({ reconnecting }),
    );
  }

  run(input: RunAgentInput): Observable<BaseEvent> {
    return this.resumed(input, () => super.run(input));
  }

  protected connect(input: RunAgentInput): Observable<BaseEvent> {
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
