// node --test (npm test): Node strips the types, so this runs with no build step or test library.
import assert from "node:assert/strict";
import { describe, test } from "node:test";

import { concat, lastValueFrom, of, throwError, toArray, type Observable } from "rxjs";

import { resumable } from "./resumable.ts";

type E = { type: string; n?: number };
const delta = (n: number): E => ({ type: "TEXT_MESSAGE_CONTENT", n });
const finished: E = { type: "RUN_FINISHED" };
const dropped = (...events: E[]): Observable<E> => concat(of(...events), throwError(() => new Error("network")));
const all = (stream: Observable<E>) => lastValueFrom(stream.pipe(toArray()));

describe("resumable", () => {
  test("a dropped stream continues after the events that arrived", async () => {
    const asked: number[] = [];
    const resume = (after: number) => {
      asked.push(after);
      return of(delta(2), finished);
    };
    const events = await all(resumable(() => dropped(delta(0), delta(1)), resume, () => false, 0));
    assert.deepEqual(events, [delta(0), delta(1), delta(2), finished]);
    assert.deepEqual(asked, [2]);
  });

  test("it reports the wait between the drop and the next event", async () => {
    const waiting: boolean[] = [];
    const note = (w: boolean) => void (waiting.at(-1) !== w && waiting.push(w));
    await all(resumable(() => dropped(delta(0)), () => of(finished), () => false, 0, note));
    assert.deepEqual(waiting, [false, true, false]);
  });

  test("a stream that ends without a final event is continued too", async () => {
    const events = await all(resumable(() => of(delta(0)), () => of(finished), () => false, 0));
    assert.deepEqual(events, [delta(0), finished]);
  });

  test("a request that never started is not retried", async () => {
    let resumed = 0;
    const resume = () => {
      resumed += 1;
      return of(finished);
    };
    await assert.rejects(all(resumable(() => dropped(), resume, () => false, 0)), /network/);
    assert.equal(resumed, 0);
  });

  test("a run the user stopped is not resumed", async () => {
    let resumed = 0;
    const resume = () => {
      resumed += 1;
      return of(finished);
    };
    await assert.rejects(all(resumable(() => dropped(delta(0)), resume, () => true, 0)), /network/);
    assert.equal(resumed, 0);
  });

  test("streams that keep ending without a final event end in an error", async () => {
    const empty = () => of<E>();
    await assert.rejects(all(resumable(() => of(delta(0)), empty, () => false, 0)), /Lost the connection/);
  });

  test("it gives up after 15 tries that bring nothing", async () => {
    let resumed = 0;
    const resume = () => {
      resumed += 1;
      return dropped();
    };
    await assert.rejects(all(resumable(() => dropped(delta(0)), resume, () => false, 0)), /network/);
    assert.equal(resumed, 15);
  });
});
