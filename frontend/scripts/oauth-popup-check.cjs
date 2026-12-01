// Headless Chromium click-through of the OAuth consent popup against the local app and mock
// (app and mock started as in scripts/dev/oauth_smoke_test.py, with the frontend built and
// STATIC_DIR=../frontend/dist). Playwright is not a project dependency; supply it, e.g.:
//   NODE_PATH=<dir with playwright> [CHROME_BIN=<chromium>] node scripts/oauth-popup-check.cjs \
//     http://localhost:8765 http://localhost:8766
// 1. COOP consent page: the opener reads popup.closed === true, the user refocuses the app, the
//    prompt keeps waiting; Authorize in the popup resumes the run and lists the mock repos.
// 2. Cancel in the popup: the tool call shows finished; the error result arrives only in
//    MESSAGES_SNAPSHOT.
// 3. Popup closed by hand: not a decline; Cancel while Connecting… ends the tool call.
// 4. The resume POST fails once after consent: no prompt is left with dead buttons. The
//    ag-ui runtime clears pending interrupts before it POSTs, so the error shows in the thread
//    and the prompt goes; if a prompt stays, it shows the error and Cancel still ends it.
// 5. Only a connect's own flow settles it: while the prompt's popup is on the consent page, a
//    forged callback in another tab, synthetic failures with a null or another flow, and a
//    sidebar Connect declined in its own popup leave the prompt waiting and its popup in place;
//    a focus check while disconnected doesn't finish it; Authorize in its popup resumes the run.
const { chromium } = require("playwright");

const APP = process.argv[2] || "http://localhost:8765";
const MOCK = process.argv[3] || "http://localhost:8766";
const PROMPT = "Call the `list_github_repos` tool now to list my GitHub repositories. Do not answer without calling it.";
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function check(cond, msg) {
  if (!cond) throw new Error("FAIL: " + msg);
  log("ok:", msg);
}

async function main() {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_BIN });
  const context = await browser.newContext();
  // Keep the opener's popup handle so the check can read `popup.closed` as the acquirer does.
  await context.addInitScript(() => {
    const open = window.open.bind(window);
    window.open = (...args) => (window.__popup = open(...args));
  });
  // COOP on the mock consent page (as a real provider/login page may send): severs the handle.
  await context.route(`${MOCK}/authorize?**`, async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, headers: { ...response.headers(), "cross-origin-opener-policy": "same-origin" } });
  });
  const page = await context.newPage();
  globalThis.__page = page;
  const agentBodies = [];
  page.on("response", async (r) => {
    if (r.url().includes("/generate/stream") && r.request().method() === "POST") {
      try { agentBodies.push(await r.text()); } catch { /* stream closed */ }
    }
  });

  const disconnect = () => page.request.delete(`${APP}/api/oauth/github`);
  const prompt = () => page.locator("div.text-sm").filter({ hasText: /Connect your/ }).filter({ has: page.getByRole("button", { name: "Cancel" }) }).last();
  const ask = async () => {
    await page.locator('[data-slot="aui_thread-list-new"]').click();
    await sleep(500);
    const before = await page.getByRole("button", { name: "Cancel" }).count();
    const input = page.locator('[data-slot="aui_composer-shell"] textarea');
    await input.fill(PROMPT);
    await input.press("Enter");
    await page.getByRole("button", { name: "Cancel" }).nth(before).waitFor({ timeout: 90_000 });
    log("credential_required prompt shown");
  };
  const toolLabels = async () => {
    for (const t of await page.locator('[data-slot="tool-group-trigger"][aria-expanded="false"]').all()) await t.click().catch(() => undefined);
    return page.locator('[data-slot="tool-fallback-trigger"]').allInnerTexts();
  };
  const waitIdle = async () => {
    for (let i = 0; i < 120; i++) {
      const labels = await toolLabels();
      if (!labels.some((l) => /Running tool|Waiting on tool/.test(l))) return labels;
      await sleep(500);
    }
    throw new Error("FAIL: a tool call stayed pending: " + (await toolLabels()).join(" | "));
  };
  // The agent stream for the run started after `n` bodies, once it has ended.
  const runDone = async (n) => {
    for (let i = 0; i < 180; i++) {
      if (agentBodies.length > n) return agentBodies[agentBodies.length - 1];
      await sleep(500);
    }
    throw new Error("FAIL: run did not end");
  };
  const providers = async () => (await (await page.request.get(`${APP}/api/oauth/providers`)).json()).providers[0];

  await disconnect();
  await page.goto(APP);
  await page.locator('[data-slot="aui_composer-shell"] textarea').waitFor();

  // 1. COOP consent page; the user returns to the app tab before approving, then approves.
  log("--- 1: popup consent under COOP, early focus, then Authorize");
  await ask();
  const [popup1] = await Promise.all([context.waitForEvent("page"), prompt().getByRole("button", { name: "Connect" }).click()]);
  await popup1.waitForURL(/localhost:8766\/authorize/, { timeout: 15_000 });
  await popup1.locator("#allow").waitFor();
  check(await page.evaluate(() => window.__popup.closed), "opener reads popup.closed === true while the COOP consent page is open");
  await page.bringToFront();
  await page.evaluate(() => window.dispatchEvent(new Event("focus")));
  await sleep(2500);
  check(await page.getByRole("button", { name: "Connecting…" }).isVisible(), "prompt still waiting (Connecting…) after focus; not declined");
  check(!(await providers()).connected, "provider not connected yet");
  let n = agentBodies.length;
  await popup1.locator("#allow").click();
  await page.getByText("agent-demo").first().waitFor({ timeout: 90_000 });
  await sleep(1500);
  check((await runDone(n)).includes("RUN_FINISHED"), "resumed run finished");
  const labels1 = await waitIdle();
  log("tool labels:", labels1.join(" | "));
  check(labels1.length > 0 && /Used tool/.test(labels1.at(-1)), `tool call finished: ${labels1.at(-1)}`);
  check((await providers()).account === "octocat@example.com", "connected as octocat@example.com");

  // 2. Decline in the popup: the callback page reports ok:false.
  log("--- 2: popup consent, Cancel at the provider");
  await disconnect();
  await ask();
  const [popup2] = await Promise.all([context.waitForEvent("page"), prompt().getByRole("button", { name: "Connect" }).click()]);
  n = agentBodies.length;
  await popup2.locator("#deny").click();
  const resume2 = await runDone(n);
  check(resume2.includes("RUN_FINISHED"), "declined run finished");
  const labels2 = await waitIdle();
  log("tool labels:", labels2.join(" | "));
  check(/Used tool|Failed tool/.test(labels2.at(-1)), `declined tool call shows finished: ${labels2.at(-1)}`);
  check(resume2.includes("MESSAGES_SNAPSHOT"), "resume stream carries MESSAGES_SNAPSHOT");
  check(/did not connect/.test(resume2), "the snapshot holds the error ToolMessage (did not connect)");
  check(!resume2.includes("TOOL_CALL_RESULT"), "error result arrives only in MESSAGES_SNAPSHOT (no TOOL_CALL_RESULT event)");
  check((await page.getByRole("button", { name: "Connecting…" }).count()) === 0, "no prompt left waiting");
  check(!(await providers()).connected, "still disconnected");
  if (!popup2.isClosed()) await popup2.close();

  // 3. Popup closed by hand: the prompt waits; Cancel ends it.
  log("--- 3: popup closed by hand, then Cancel while Connecting…");
  await ask();
  const [popup3] = await Promise.all([context.waitForEvent("page"), prompt().getByRole("button", { name: "Connect" }).click()]);
  await popup3.locator("#allow").waitFor();
  await popup3.close();
  await page.bringToFront();
  await page.evaluate(() => window.dispatchEvent(new Event("focus")));
  await sleep(1500);
  check(await page.getByRole("button", { name: "Connecting…" }).isVisible(), "closed popup is not read as a decline");
  n = agentBodies.length;
  await prompt().getByRole("button", { name: "Cancel" }).click();
  check((await runDone(n)).includes("RUN_FINISHED"), "cancelled run finished");
  const labels3 = await waitIdle();
  log("tool labels:", labels3.join(" | "));
  check(/Used tool|Failed tool/.test(labels3.at(-1)), `cancelled tool call shows finished: ${labels3.at(-1)}`);
  check((await page.getByRole("button", { name: "Connecting…" }).count()) === 0, "prompt gone after Cancel");

  // 4. Consent succeeds but the resume submit fails once: no dead prompt.
  log("--- 4: resume POST fails once");
  await disconnect();
  await ask();
  let failed = 0;
  await page.route(`${APP}/generate/stream**`, async (route) => {
    if (route.request().method() === "POST" && failed === 0) {
      failed++;
      return route.abort("failed");
    }
    return route.fallback();
  });
  const [popup4] = await Promise.all([context.waitForEvent("page"), prompt().getByRole("button", { name: "Connect" }).click()]);
  await popup4.locator("#allow").click();
  for (let i = 0; i < 40 && failed === 0; i++) await sleep(250);
  check(failed === 1, "the resume POST was rejected once");
  await sleep(1000);
  check(await page.getByText("Failed to fetch").last().isVisible(), "the failed resume's error is shown");
  if (await prompt().isVisible()) {
    check(await prompt().getByRole("button", { name: "Connect" }).isEnabled(), "prompt kept: Connect is live again");
    n = agentBodies.length;
    await prompt().getByRole("button", { name: "Cancel" }).click();
    check((await runDone(n)).includes("RUN_FINISHED"), "run finished after Cancel");
  } else {
    log("ok: the runtime dropped the prompt with the failed resume (no dead buttons)");
  }
  check((await page.getByRole("button", { name: "Connecting…" }).count()) === 0, "no prompt left waiting");
  await page.unroute(`${APP}/generate/stream**`);

  // 5. Results of other flows don't settle a pending connect.
  log("--- 5: other flows' results leave a pending connect alone");
  await disconnect();
  await page.goto(APP); // step 4 leaves its thread paused in the runtime; also refreshes the sidebar
  await page.locator('[data-slot="aui_composer-shell"] textarea').waitFor();
  await ask();
  const [popup5] = await Promise.all([context.waitForEvent("page"), prompt().getByRole("button", { name: "Connect" }).click()]);
  await popup5.locator("#allow").waitFor();
  const stale = await context.newPage();
  await stale.goto(`${APP}/api/oauth/callback?state=forged&code=x`);
  check(/already used/.test(await stale.content()), "a forged callback in another tab shows its error page");
  await stale.close();
  await page.evaluate(() => {
    const base = { type: "agent-oauth", ok: false, error: "not yours" };
    const channel = new BroadcastChannel("agent-oauth");
    channel.postMessage({ ...base, provider: null, flow: null });
    channel.postMessage({ ...base, provider: "github", flow: "another-flow" });
    channel.close();
    window.postMessage({ ...base, provider: "github", flow: null }, window.location.origin);
  });
  const sidebar = page.locator("div.border-t").filter({ hasText: "Connections" });
  const [popup6] = await Promise.all([context.waitForEvent("page"), sidebar.getByRole("button", { name: "Connect" }).click()]);
  check(popup6 !== popup5, "the sidebar Connect opened its own popup window");
  await popup6.locator("#deny").click();
  await sleep(1500);
  check(/localhost:8766\/authorize/.test(popup5.url()) && !popup5.isClosed(), "the prompt's popup is still on its consent page");
  await page.bringToFront();
  await page.evaluate(() => window.dispatchEvent(new Event("focus")));
  await sleep(1500);
  check(await page.getByRole("button", { name: "Connecting…" }).isVisible(), "prompt still waiting after other flows' failures and a focus check");
  check(!(await providers()).connected, "still disconnected");
  n = agentBodies.length;
  await popup5.locator("#allow").click();
  check((await runDone(n)).includes("RUN_FINISHED"), "Authorize in the prompt's own popup resumed the run");
  const labels5 = await waitIdle();
  check(/Used tool/.test(labels5.at(-1)), `tool call finished: ${labels5.at(-1)}`);
  check((await providers()).connected, "connected");

  await page.screenshot({ path: require("os").tmpdir() + "/oauth-popup-check.png", fullPage: true });
  await browser.close();
  log("PASS");
}

main().catch(async (e) => {
  try { await globalThis.__page?.screenshot({ path: require("os").tmpdir() + "/oauth-popup-fail.png", fullPage: true }); } catch {}
  console.error(e);
  process.exit(1);
});
