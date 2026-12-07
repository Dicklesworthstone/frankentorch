/**
 * `bun run smoke [origin]`: checks a running copy of the site (default https://frankentorch.com) the way
 * a visitor meets it. HTTP first: pages, the 404, the www redirect, the engine's content type, caching
 * of hashed files (and not of a 404 among them). Then in
 * Chrome: no code box scrolls up and down, retraining the opening run reproduces the fingerprint the build recorded, strict and
 * hardened tapes agree, fresh casebook draws match PyTorch, the lab reads a digit, retrains to the
 * build's exact weights, reruns Newton where the surface is clicked, learns a new filter kernel and races
 * every optimizer from a clicked point, every scheduler steps again at a new period, the header marks each
 * chapter as it is read, no figure fails to start, and nothing logs an error.
 */
import { chromium } from "playwright-core";

const origin = (process.argv[2] ?? "https://frankentorch.com").replace(/\/$/, "");
const UA = "frankentorch-perf (+https://github.com/Dicklesworthstone/frankentorch)";
const problems: string[] = [];
const ok: string[] = [];
const expect = (pass: boolean, what: string) => (pass ? ok : problems).push(what);
const get = (path: string, init: RequestInit = {}) => fetch(origin + path, { ...init, headers: { "user-agent": UA } });

/* ---------- HTTP ---------- */
for (const path of ["/", "/start/"]) {
  const res = await get(path);
  expect(res.status === 200 && (res.headers.get("content-type") ?? "").includes("text/html"), `${path} is 200 HTML`);
}
const missing = await get("/no-such-page");
expect(missing.status === 404 && (await missing.text()).includes("No page"), "an unknown path gets the 404 page with status 404");
const home = await (await get("/")).text();
const config = JSON.parse(home.match(/id="ft-config">(.*?)<\/script>/)?.[1] ?? "{}") as Record<string, string>;
const wasm = await get(config.wasm ?? "/missing.wasm", { method: "HEAD" });
expect(wasm.ok && wasm.headers.get("content-type") === "application/wasm", `the engine is served as application/wasm (${wasm.headers.get("content-type")})`);
expect(/immutable/.test(wasm.headers.get("cache-control") ?? ""), "the engine is cached as immutable");
const font = home.match(/rel="preload" href="(\/assets\/[^"]+\.woff2)"/)?.[1];
const fontRes = await get(font ?? "/missing.woff2", { method: "HEAD" });
expect(fontRes.ok && /immutable/.test(fontRes.headers.get("cache-control") ?? ""), `the preloaded font has a hashed name and is cached as immutable (${font})`);
const weightsFile = home.match(/data-file="safetensors" href="(\/assets\/[^"]+)"/)?.[1];
const weightsRes = await get(weightsFile ?? "/missing.safetensors");
const weightsBytes = new Uint8Array(await weightsRes.arrayBuffer());
expect(
  weightsRes.ok && /immutable/.test(weightsRes.headers.get("cache-control") ?? "") && weightsBytes.length > 1000 && weightsBytes[8] === 0x7b,
  `the build's safetensors file downloads, cached as immutable (${weightsFile}, ${weightsBytes.length} bytes)`,
);
const gone = await get("/assets/no-such-file.js", { method: "HEAD" });
expect(gone.status === 404 && !/immutable/.test(gone.headers.get("cache-control") ?? ""), `a missing file under /assets/ is a 404 that browsers won't keep (${gone.headers.get("cache-control")})`);
if (origin === "https://frankentorch.com") {
  const www = await fetch("https://www.frankentorch.com/start/", { redirect: "manual", headers: { "user-agent": UA } });
  expect(www.status === 308 && www.headers.get("location") === "https://frankentorch.com/start/", `www redirects to the apex with 308 (${www.status} → ${www.headers.get("location")})`);
}

/* ---------- In the browser ---------- */
const browser = await chromium.launch({ channel: "chrome", headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, userAgent: UA });
const errors: string[] = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
await page.goto(origin + "/", { waitUntil: "networkidle" });

// A code box that scrolls up and down takes any wheel or trackpad swipe that starts over it, and the page
// stops for the rest of the swipe. Each one, in every tab, on both pages, at a desktop's width and a
// phone's, shows its whole height.
const tallBoxes = () => {
  const hid = [...document.querySelectorAll<HTMLElement>("[hidden]")].filter((h) => h.querySelector("pre"));
  for (const h of hid) h.hidden = false;
  const found = [...document.querySelectorAll<HTMLElement>("pre")]
    .filter((p) => /auto|scroll/.test(getComputedStyle(p).overflowY) && p.scrollHeight > p.clientHeight)
    .map((p) => `${(p.closest("[data-fig]") as HTMLElement | null)?.dataset.fig ?? "page"} +${p.scrollHeight - p.clientHeight}px`);
  for (const h of hid) h.hidden = true;
  return found;
};
const tall = (await page.evaluate(tallBoxes)).map((t) => `/ at 1440px: ${t}`);
for (const [path, width, height] of [["/", 390, 844], ["/start/", 1440, 900], ["/start/", 390, 844]] as const) {
  const other = await browser.newPage({ viewport: { width, height }, userAgent: UA });
  // These pages count toward "nothing logs an error" too: the guide is met only here.
  other.on("pageerror", (e) => errors.push(`${path} at ${width}px: ${e.message}`));
  other.on("console", (m) => m.type() === "error" && errors.push(`${path} at ${width}px: ${m.text()}`));
  await other.goto(origin + path, { waitUntil: "networkidle" });
  for (const t of await other.evaluate(tallBoxes)) tall.push(`${path} at ${width}px: ${t}`);
  await other.close();
}
expect(tall.length === 0, `no code box scrolls up and down${tall.length ? `: ${tall.join(", ")}` : ""}`);

await page.click("[data-again]");
await page.waitForFunction(() => /Run 2/.test(document.querySelector('[data-fig="trainer"] [data-out="runs"]')?.textContent ?? ""), null, { timeout: 60_000 });
const runs = (await page.textContent('[data-fig="trainer"] [data-out="runs"]')) ?? "";
expect(/identical to run 1, which the build recorded/.test(runs), `retraining reproduces the recorded run ("${runs.trim()}")`);

// The method map: the build counted each family's methods for its tile, and the page sorts the names it
// downloads into families again when a tile is pressed. Each tile lists as many as it shows.
// Every jump below is instant: once a check has focused something on the page, the site's CSS scrolls
// smoothly, and a click made mid-scroll can leave a figure off screen, where it pauses.
await page.evaluate(() => document.getElementById("lookup")?.scrollIntoView({ behavior: "instant" }));
await page.waitForSelector('[data-fig="lookup"][data-ready]', { timeout: 60_000 });
const tiles = await page.evaluate(() =>
  [...document.querySelectorAll<HTMLElement>('[data-fig="lookup"] [data-family]')].map((t) => [t.dataset.family!, t.querySelector("span")?.textContent ?? ""] as const),
);
const miscounted: string[] = [];
for (const [family, n] of tiles) {
  await page.click(`[data-fig="lookup"] [data-family="${family}"]`);
  const listed = await page
    .waitForFunction(([family, n]) => (document.querySelector('[data-fig="lookup"] .look-count')?.textContent ?? "").startsWith(`${n} session methods in ${family}`), [family, n], { timeout: 30_000 })
    .then(
      () => true,
      () => false,
    );
  if (!listed) miscounted.push(`${family} shows ${n}: "${await page.textContent('[data-fig="lookup"] .look-count')}"`);
}
expect(tiles.length > 0 && miscounted.length === 0, `each of the ${tiles.length} family tiles lists as many methods as it shows${miscounted.length ? `; not ${miscounted.join("; ")}` : ""}`);

// The page already holds the build's tape and casebook, so each check below first waits for the figure
// to mount and then for a sign that only a live answer from the engine leaves.
// Playwright sends the function's source to the page, so the mode travels as its argument.
const ledgerSays = (mode: string) => (document.querySelector('[data-fig="tape"] [data-out="ledger"]')?.textContent ?? "").includes(`mode initialized to ${mode}`);
await page.evaluate(() => document.getElementById("tape")?.scrollIntoView({ behavior: "instant" }));
await page.waitForSelector('[data-fig="tape"][data-ready]', { timeout: 60_000 });
const fp = '[data-fig="tape"] [data-out="fp"]';
await page.waitForFunction(ledgerSays, "Strict", { timeout: 60_000 });
const strict = await page.textContent(fp);
await page.click('[data-fig="tape"] [data-seg="mode"] [data-v="hardened"]');
const hardened = await page.waitForFunction(ledgerSays, "Hardened", { timeout: 60_000 }).then(
  () => true,
  () => false,
);
expect(hardened, `the tape ran live in both modes${hardened ? "" : `: ${await page.textContent('[data-fig="tape"] [data-out="node"]')}`}`);
// Without a hardened answer the readout would still hold the strict one, and match itself.
const hardenedFp = await page.textContent(fp);
expect(hardened && !!strict && strict === hardenedFp, `strict and hardened tapes share a fingerprint (${strict} and ${hardenedFp})`);

await page.evaluate(() => document.getElementById("casebook")?.scrollIntoView({ behavior: "instant" }));
await page.waitForSelector('[data-fig="casebook"][data-ready]', { timeout: 60_000 });
await page.click('[data-fig="casebook"] [data-act="rerun"]');
await page.waitForFunction(() => !document.querySelector('[data-fig="casebook"]')?.hasAttribute("data-busy"), null, { timeout: 60_000 });
const status = (await page.textContent('[data-fig="casebook"] .case-status')) ?? "";
const mismatches = await page.evaluate(() => document.querySelectorAll('[data-fig="casebook"] .case-v.ft .no').length);
expect(/^Computed in this tab/.test(status) && mismatches === 0, `fresh casebook draws, computed live, all match PyTorch (${mismatches} mismatches; "${status.slice(0, 80)}")`);

// The lab. On mount the digits figure puts the test set's first digit on the pad and asks the engine to read it.
const digit = (out: string) => `[data-fig="digits"] [data-out="${out}"]`;
await page.evaluate(() => document.getElementById("digits")?.scrollIntoView({ behavior: "instant" }));
await page.waitForSelector('[data-fig="digits"][data-ready]', { timeout: 60_000 });
const read = await page.waitForFunction((sel) => /sure, and it is a \d/.test(document.querySelector(sel)?.textContent ?? ""), digit("conf"), { timeout: 60_000 }).then(
  () => true,
  () => false,
);
expect(read, `the engine reads a test digit on the pad (${await page.textContent(digit("conf"))})`);
await page.click('[data-fig="digits"] [data-act="train"]');
await page.waitForFunction((sel) => /Run 1/.test(document.querySelector(sel)?.textContent ?? ""), digit("status"), { timeout: 60_000 });
const trained = (await page.textContent(digit("status"))) ?? "";
expect(/identical to the ones the build trained/.test(trained), `training on real handwriting in the tab reproduces the build's weights ("${trained.trim()}")`);
// The downloads figure starts only when it comes near, as when a reader scrolls on to it; it then serves
// the files the tab just wrote, however the two figures' starts fell around the training.
await page.evaluate(() => document.querySelector('[data-fig="weights"]')?.scrollIntoView({ behavior: "instant" }));
await page.waitForSelector('[data-fig="weights"][data-ready]', { timeout: 60_000 });
const switched = await page
  .waitForFunction(() => {
    const hrefs = [...document.querySelectorAll<HTMLAnchorElement>('[data-fig="weights"] a[data-file]')].map((a) => a.href);
    return hrefs.length === 2 && hrefs.every((h) => h.startsWith("blob:"));
  }, null, { timeout: 10_000 })
  .then(
    () => true,
    () => false,
  );
expect(switched, "the downloads switch to the files the tab wrote");

await page.evaluate(() => document.getElementById("newton")?.scrollIntoView({ behavior: "instant" }));
await page.waitForSelector('[data-fig="newton"][data-ready]', { timeout: 60_000 });
const hessian = '[data-fig="newton"] [data-out="hessian"]';
await page.waitForFunction((sel) => (document.querySelector(sel)?.textContent ?? "").length > 0, hessian);
const before = await page.textContent(hessian);
const surface = page.locator('[data-fig="newton"] canvas');
const box = (await surface.boundingBox())!;
await surface.click({ position: { x: box.width * 0.2, y: box.height * 0.3 } });
const moved = await page
  .waitForFunction(
    ([sel, was]) => !document.querySelector('[data-fig="newton"]')?.hasAttribute("data-busy") && document.querySelector(sel!)?.textContent !== was,
    [hessian, before],
    { timeout: 60_000 },
  )
  .then(
    () => true,
    () => false,
  );
expect(moved, `a click on the surface runs Newton from there, with a new Hessian (${before} → ${await page.textContent(hessian)})`);

// The filter lab: a new kernel is learned in the tab, back to within a hair of the real one.
await page.evaluate(() => document.getElementById("filter")?.scrollIntoView({ behavior: "instant" }));
await page.waitForSelector('[data-fig="filter"][data-ready]', { timeout: 60_000 });
// The recorded run's fingerprint, once its file is in: read before then, it is null, and any run differs from that.
await page.waitForFunction(() => document.querySelector('[data-fig="filter"]')?.hasAttribute("data-fp"), null, { timeout: 60_000 });
const filterFp = await page.getAttribute('[data-fig="filter"]', "data-fp");
await page.click('[data-fig="filter"] [data-seg="kernel"] [data-v="blur"]');
const learned = await page
  .waitForFunction(() => /Trained in this tab in \d+ ms/.test(document.querySelector('[data-fig="filter"] [data-out="status"]')?.textContent ?? ""), null, { timeout: 60_000 })
  .then(
    () => true,
    () => false,
  );
// An empty or missing readout is no gap at all, not a gap of 0.
const gapText = ((await page.textContent('[data-fig="filter"] [data-out="gap"]')) ?? "").trim();
const gap = gapText ? Number(gapText.replaceAll("−", "-")) : NaN;
const filterNow = await page.getAttribute('[data-fig="filter"]', "data-fp");
expect(learned && gap < 1e-6 && filterNow !== filterFp, `the filter lab learns the blur kernel in the tab, every weight within ${gap} (${filterFp} → ${filterNow})`);

// The race: a click on the surface races all fifteen optimizers from there.
await page.evaluate(() => document.getElementById("race")?.scrollIntoView({ behavior: "instant" }));
await page.waitForSelector('[data-fig="race"][data-ready]', { timeout: 60_000 });
await page.waitForFunction(() => document.querySelector('[data-fig="race"]')?.hasAttribute("data-fp"), null, { timeout: 60_000 });
const raceFp = await page.getAttribute('[data-fig="race"]', "data-fp");
const track = page.locator('[data-fig="race"] canvas.rc-fg');
const tbox = (await track.boundingBox())!;
await track.click({ position: { x: tbox.width * 0.72, y: tbox.height * 0.22 } });
const raced = await page
  .waitForFunction((was) => { const f = document.querySelector('[data-fig="race"]'); return !!f && !f.hasAttribute("data-busy") && f.getAttribute("data-fp") !== was; }, raceFp, { timeout: 60_000 })
  .then(
    () => true,
    () => false,
  );
const rows = await page.locator('[data-fig="race"] .rc-board li').count();
const from = (await page.textContent('[data-fig="race"] [data-out="start"]')) ?? "";
expect(raced && rows === 15 && from !== "(−0.3, −0.6)", `a click on the surface races all ${rows} optimizers live from ${from} (${raceFp} → ${await page.getAttribute('[data-fig="race"]', "data-fp")})`);

// Every scheduler, stepped again in the tab at a new period.
await page.evaluate(() => document.getElementById("schedules")?.scrollIntoView({ behavior: "instant" }));
await page.waitForSelector('[data-fig="schedules"][data-ready]', { timeout: 60_000 });
const schedFp = await page.getAttribute('[data-fig="schedules"]', "data-fp");
await page.locator('[data-fig="schedules"] input[type="range"]').fill("12");
await page.click('[data-fig="schedules"] button.sc[data-name="StepLR"]');
const restepped = await page
  .waitForFunction(() => document.querySelector('[data-fig="schedules"] [data-out="call"]')?.textContent === "StepLR::new(&opt, 12).gamma(0.5)", null, { timeout: 60_000 })
  .then(
    () => true,
    () => false,
  );
const schedNow = await page.getAttribute('[data-fig="schedules"]', "data-fp");
expect(restepped && !!schedNow && schedNow !== schedFp, `the schedules are stepped live at a period of 12 ("${await page.textContent('[data-fig="schedules"] [data-out="call"]')}", ${schedFp} → ${schedNow})`);

// The header marks the chapter being read: with each chapter's opener at the top of the window, its own link
// is the one marked, in the bar and in the menu alike.
const chapters = await page.evaluate(() => [...document.querySelectorAll<HTMLElement>("[data-chapter]")].map((c) => c.dataset.chapter!));
const unmarked: string[] = [];
for (const id of chapters) {
  await page.evaluate((id) => document.getElementById(id)?.scrollIntoView({ behavior: "instant" }), id);
  const marked = await page
    .waitForFunction(
      (id) => {
        const on = [...document.querySelectorAll<HTMLElement>("[data-spy][aria-current]")];
        return on.length > 0 && on.length === document.querySelectorAll(`[data-spy="${id}"]`).length && on.every((a) => a.dataset.spy === id);
      },
      id,
      { timeout: 5_000 },
    )
    .then(
      () => true,
      () => false,
    );
  if (!marked) unmarked.push(id);
}
expect(chapters.length > 0 && unmarked.length === 0, `the header marks each of the ${chapters.length} chapters as it is read${unmarked.length ? `; not ${unmarked.join(", ")}` : ""}`);
const broken = await page.evaluate(() => [...document.querySelectorAll(".fig-error")].map((n) => (n.closest("[data-fig]") as HTMLElement | null)?.dataset.fig ?? "?"));
expect(broken.length === 0, `no figure failed to start${broken.length ? `: ${broken.join(", ")}` : ""}`);

expect(errors.length === 0, `no errors in the console${errors.length ? `: ${errors.join(" | ")}` : ""}`);
await browser.close();

for (const line of ok) console.log(`  ok    ${line}`);
for (const line of problems) console.log(`  FAIL  ${line}`);
if (problems.length) process.exit(1);
console.log(`Smoke passed against ${origin}: ${ok.length} checks.`);
