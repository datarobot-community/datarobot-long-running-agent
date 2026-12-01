import { Observable, type Subscription } from "rxjs";

type RunEvent = { type: string };

const FINAL = new Set(["RUN_FINISHED", "RUN_ERROR"]);
// About a minute of tries: long enough for a restart, and for a killed run to read as stale.
const ATTEMPTS = 15;
const MAX_DELAY_STEPS = 5;
const LOST = "Lost the connection to the agent. Reload the page to see where the run stands.";

/**
 * A run's event stream that survives a dropped connection.
 *
 * A stream that fails, or ends without a final event, after it delivered at least one event is
 * continued with `resume(n)`, where `n` is how many events arrived so far: the server sends the
 * run's events from that index (`GET /api/threads/{id}/run/events?after=n`), from any replica.
 * It gives up with an error after `ATTEMPTS` tries in a row that bring nothing, and ends
 * quietly once `aborted()` is true (the user stopped the run). `onReconnecting(true)` marks the drop, `false` the next event or
 * the end.
 */
export function resumable<E extends RunEvent>(
  start: () => Observable<E>,
  resume: (after: number) => Observable<E>,
  aborted: () => boolean,
  delayMs = 1000,
  onReconnecting: (waiting: boolean) => void = () => {},
): Observable<E> {
  return new Observable<E>((out) => {
    let count = 0;
    let final = false;
    let tries = 0;
    let inner: Subscription | undefined;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const open = (source: Observable<E>) => {
      inner = source.subscribe({
        next: (event) => {
          count += 1;
          tries = 0;
          onReconnecting(false);
          final = FINAL.has(event.type);
          out.next(event);
        },
        error: (error) => again(() => out.error(error), error),
        complete: () => (final ? out.complete() : again(() => out.complete(), new Error(LOST))),
      });
    };
    // `giveUp` ends a stream that is not continued; `lost` is the error once the tries run out.
    const again = (giveUp: () => void, lost: unknown) => {
      tries += 1;
      if (count === 0 || aborted() || tries > ATTEMPTS) {
        onReconnecting(false);
        return tries > ATTEMPTS ? out.error(lost) : giveUp();
      }
      onReconnecting(true);
      timer = setTimeout(() => open(resume(count)), delayMs * Math.min(tries, MAX_DELAY_STEPS));
    };

    open(start());
    return () => {
      onReconnecting(false);
      clearTimeout(timer);
      inner?.unsubscribe();
    };
  });
}
