import {
  EventType,
  type BaseEvent,
  type CustomEvent,
  type MiddlewareFunction,
} from "@ag-ui/client";
import { tap } from "rxjs";
import { create } from "zustand";

/** Memories the mem0 plugin recalled for a user message, by message id (the `memory_recall`
 * event, plugins/mem0/middleware.py). Live runs only: a reloaded thread shows none. */
export const useMemoryRecall = create<Record<string, string[]>>(() => ({}));

const MEMORY_RECALL = "memory_recall";

/** HttpAgent middleware: records each recall; events pass through unchanged. */
export const trackMemoryRecall: MiddlewareFunction = (input, next) =>
  next.run(input).pipe(
    tap((event: BaseEvent) => {
      if (
        event.type === EventType.CUSTOM &&
        (event as CustomEvent).name === MEMORY_RECALL
      ) {
        const { messageId, memories } = (event as CustomEvent).value as {
          messageId: string;
          memories: string[];
        };
        useMemoryRecall.setState({ [messageId]: memories });
      }
    }),
  );
