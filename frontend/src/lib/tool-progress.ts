import {
  EventType,
  type BaseEvent,
  type CustomEvent,
  type MiddlewareFunction,
} from "@ag-ui/client";
import { tap } from "rxjs";
import { create } from "zustand";

/** Live progress of running tool calls, by call id: when each started and the latest
 * `tool_progress` text its tool sent (core/progress.py). Live runs only: a reloaded thread
 * shows none. */
export type ToolProgress = { startedAt: number; text?: string };

export const useToolProgress = create<Record<string, ToolProgress>>(() => ({}));

const TOOL_PROGRESS = "tool_progress";

/** HttpAgent middleware: records each tool call's start and progress; events pass through unchanged. */
export const trackToolProgress: MiddlewareFunction = (input, next) =>
  next.run(input).pipe(
    tap((event: BaseEvent) => {
      if (event.type === EventType.TOOL_CALL_START) {
        const id = (event as BaseEvent & { toolCallId: string }).toolCallId;
        useToolProgress.setState({ [id]: { startedAt: Date.now() } });
      } else if (
        event.type === EventType.CUSTOM &&
        (event as CustomEvent).name === TOOL_PROGRESS
      ) {
        const { toolCallId, text } = (event as CustomEvent).value as {
          toolCallId: string;
          text: string;
        };
        const now = useToolProgress.getState()[toolCallId];
        useToolProgress.setState({
          [toolCallId]: { startedAt: now?.startedAt ?? Date.now(), text },
        });
      }
    }),
  );
