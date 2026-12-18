// node --test (npm test): Node strips the types, so this runs with no build step or test library.
import assert from "node:assert/strict";
import { test } from "node:test";

import type { RunAgentInput } from "@ag-ui/core";

(globalThis as { window?: object }).window = {}; // api.ts reads the page's config on import
const { agent } = await import("./agent.ts");
const stop = () => agent.stop(); // what the composer's Stop sends
agent.threadId = "t1";

const sent: { url: string; body: unknown }[] = [];
const streams: ReadableStreamDefaultController<Uint8Array>[] = []; // run streams the stub opened
let busy = 0; // starts the stub refuses with 409 before it opens a stream
let unrecorded = 0; // cancels the stub answers 404, as before the run's record is written
const posted: string[] = []; // the run ids of the starts the stub got
globalThis.fetch = async (url, init) => {
  if (String(url).endsWith("/run/cancel")) {
    sent.push({ url: String(url), body: JSON.parse(String(init?.body)) });
    if (unrecorded > 0) {
      unrecorded -= 1;
      return new Response("{}", { status: 404 });
    }
    return new Response("{}");
  }
  if (init?.method === "POST") posted.push(JSON.parse(String(init.body)).runId);
  if (init?.method === "POST" && busy > 0) {
    busy -= 1;
    const detail = JSON.stringify({ detail: "The thread already has a run in progress" });
    return new Response(detail, { status: 409, headers: { "content-type": "application/json" } });
  }
  const body = new ReadableStream<Uint8Array>({ start: (controller) => void streams.push(controller) });
  return new Response(body, { headers: { "content-type": "text/event-stream" } });
};

const input = (runId: string): RunAgentInput => ({
  threadId: "t1",
  runId,
  messages: [],
  tools: [],
  context: [],
  state: {},
  forwardedProps: {},
});
const send = (stream: number, type: string) =>
  streams[stream].enqueue(new TextEncoder().encode(`data: ${JSON.stringify({ type, threadId: "t1", runId: "r" })}\n\n`));
async function until(done: () => boolean, ms = 3000) {
  for (const deadline = Date.now() + ms; !done(); await new Promise((r) => setTimeout(r, 5))) {
    if (Date.now() > deadline) throw new Error("timed out");
  }
}
const follow = (runId: string, ids: (string | undefined)[] = []) =>
  new Promise<void>((resolve) =>
    agent.run(input(runId)).subscribe({ next: () => ids.push(agent.runId), complete: resolve, error: resolve }),
  );

test("Stop names the run the page started, and no run it only attached to", async () => {
  agent.run(input("r1"));
  await stop();
  agent["connect"](input("r2")); // a run already going, followed again: its record is written
  await stop();
  const url = "/api/threads/t1/run/cancel";
  assert.deepEqual(sent, [
    { url, body: { run_id: "r1" } },
    { url, body: {} },
  ]);
});

test("a stream followed again after a drop no longer names its run: it follows the thread's latest", async () => {
  const ids: (string | undefined)[] = [];
  const n = streams.length;
  const ended = follow("r1", ids);
  await until(() => streams.length === n + 1);
  send(n, "RUN_STARTED");
  await until(() => ids.length === 1);
  streams[n].error(new Error("dropped"));
  await until(() => streams.length === n + 2); // GET /run/events?after=1, a second later
  send(n + 1, "RUN_FINISHED");
  streams[n + 1].close();
  await ended;
  assert.deepEqual(ids, ["r1", undefined]);
});

test("a run's id is forgotten when its stream ends, unless a newer run took its place", async () => {
  let n = streams.length;
  const first = follow("r1");
  await until(() => streams.length === n + 1);
  send(n, "RUN_FINISHED");
  streams[n].close();
  await first;
  assert.equal(agent.runId, undefined);

  n = streams.length;
  const older = follow("r2");
  await until(() => streams.length === n + 1);
  agent.run(input("r3")); // a newer run started before the older stream ended
  send(n, "RUN_FINISHED");
  streams[n].close();
  await older;
  assert.equal(agent.runId, "r3");
});

test("a start refused as busy (409) is tried again: the run it waits on is still stopping", async () => {
  busy = 1;
  const n = streams.length;
  const ended = follow("r4");
  await until(() => streams.length === n + 1); // the second try opened the run's stream
  send(n, "RUN_FINISHED");
  streams[n].close();
  await ended;
  assert.equal(busy, 0);
});

test("a start stopped while it waits to try again is not sent again, even once a new run starts", async () => {
  busy = 1;
  posted.length = 0;
  const ended = follow("r5");
  await until(() => busy === 0); // the stub refused the first try
  agent.abortRun(); // Stop
  agent.abortController = new AbortController(); // the next send's, as runAgent sets it
  await new Promise((r) => setTimeout(r, 1200)); // past the wait before a second try
  assert.deepEqual(posted, ["r5"]);
  await ended;
});

test("a stop before the server has recorded the run (404) is sent again, naming that run", async () => {
  unrecorded = 1;
  sent.length = 0;
  agent.run(input("r6"));
  await stop();
  const url = "/api/threads/t1/run/cancel";
  assert.deepEqual(sent, [
    { url, body: { run_id: "r6" } },
    { url, body: { run_id: "r6" } },
  ]);
});

test("a stop naming no run is not sent again after a 404: a newer run would take it", async () => {
  unrecorded = 1;
  sent.length = 0;
  agent["connect"](input("r7")); // attached: no run id to name
  await assert.rejects(stop());
  assert.deepEqual(sent, [{ url: "/api/threads/t1/run/cancel", body: {} }]);
});
