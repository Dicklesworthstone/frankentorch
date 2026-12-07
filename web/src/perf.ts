/**
 * `bun run perf [origin] [--runs=N] [--device=desktop|phone|both] [--trace=DIR]`: measures the home page
 * in Chrome the way a visitor meets it, by default against the local `bun run dev` server.
 *
 *   load    a cold load: FCP, LCP, CLS, total blocking time and the long tasks behind it
 *   scroll  top to bottom at a steady speed: frame times, frames over budget, long animation frames
 *           (with the script that caused each), layout shifts
 *   idle    five seconds at the top and five at the bottom: main-thread time spent with nothing moving
 *
 * The phone is a 390 × 844 screen at 3× with the CPU slowed 6×, which is closer to a mid-range phone
 * than to this machine. With --trace, one run per device is also traced and the renderer's main thread
 * is broken down by self time, which is what names a hotspot.
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { chromium, type Browser, type BrowserContext, type Page } from "playwright-core";

const argv = process.argv.slice(2);
const flag = (name: string, fallback: string) => argv.find((a) => a.startsWith(`--${name}=`))?.split("=")[1] ?? fallback;
const origin = (argv.find((a) => !a.startsWith("--")) ?? "http://127.0.0.1:8799").replace(/\/$/, "");
const runs = Number(flag("runs", "3"));
const which = flag("device", "both");
const traceDir = flag("trace", "");
/** Adds who invalidated style and layout, and the script stack behind each forced layout. Heavier. */
const deep = argv.includes("--deep");
const UA_TAG = "frankentorch-perf (+https://github.com/Dicklesworthstone/frankentorch)";

interface Device {
  name: string;
  viewport: { width: number; height: number };
  dpr: number;
  cpu: number;
  touch: boolean;
  speed: number;
}
const DEVICES: Device[] = [
  { name: "desktop", viewport: { width: 1440, height: 900 }, dpr: 2, cpu: 1, touch: false, speed: 1800 },
  { name: "phone", viewport: { width: 390, height: 844 }, dpr: 3, cpu: 6, touch: true, speed: 1400 },
].filter((d) => which === "both" || d.name === which);

/** Collects what the page reports about itself, from the first byte. */
const PROBE = () => {
  const P = { frames: [] as unknown[], loaf: [] as unknown[], long: [] as unknown[], shifts: [] as unknown[], lcp: [] as unknown[], paint: [] as unknown[], recording: false };
  (window as unknown as { __perf: typeof P }).__perf = P;
  const watch = (type: string, into: unknown[], map: (e: any) => unknown) => {
    try {
      new PerformanceObserver((list) => {
        for (const e of list.getEntries()) into.push(map(e));
      }).observe({ type, buffered: true });
    } catch {}
  };
  watch("long-animation-frame", P.loaf, (e) => ({
    start: e.startTime,
    duration: e.duration,
    blocking: e.blockingDuration,
    render: e.renderStart ? e.startTime + e.duration - e.renderStart : 0,
    style: e.styleAndLayoutStart ? e.startTime + e.duration - e.styleAndLayoutStart : 0,
    scripts: (e.scripts ?? []).map((s: any) => ({
      invoker: s.invoker,
      source: `${(s.sourceURL || "").split("/").pop()}:${s.sourceFunctionName || "?"}:${s.sourceCharPosition}`,
      duration: s.duration,
      layout: s.forcedStyleAndLayoutDuration,
    })),
  }));
  watch("longtask", P.long, (e) => ({ start: e.startTime, duration: e.duration }));
  watch("layout-shift", P.shifts, (e) => ({
    start: e.startTime,
    value: e.value,
    recent: e.hadRecentInput,
    nodes: (e.sources ?? []).map((s: any) => (s.node ? `${s.node.nodeName}.${s.node.className ?? ""}` : "?")),
  }));
  watch("largest-contentful-paint", P.lcp, (e) => ({ start: e.startTime, size: e.size, el: e.element ? `${e.element.nodeName}.${e.element.className}` : "?" }));
  watch("paint", P.paint, (e) => ({ name: e.name, start: e.startTime }));
};

const q = (xs: number[], p: number) => {
  if (!xs.length) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))]!;
};
const r1 = (v: number) => Math.round(v * 10) / 10;
const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);

async function open(browser: Browser, d: Device): Promise<{ ctx: BrowserContext; page: Page }> {
  const ctx = await browser.newContext({
    viewport: d.viewport,
    deviceScaleFactor: d.dpr,
    isMobile: d.touch,
    hasTouch: d.touch,
    userAgent: `${await browser.newBrowserCDPSession().then(async (s) => ((await s.send("Browser.getVersion")) as { userAgent: string }).userAgent)} ${UA_TAG}`,
  });
  const page = await ctx.newPage();
  await page.addInitScript(PROBE);
  const cdp = await ctx.newCDPSession(page);
  if (d.cpu > 1) await cdp.send("Emulation.setCPUThrottlingRate", { rate: d.cpu });
  return { ctx, page };
}

/** Self time per trace event on the renderer's main thread, so nested work isn't counted twice. */
function mainThreadBreakdown(trace: { traceEvents: any[] }) {
  const names = new Map<string, string>();
  for (const e of trace.traceEvents) if (e.ph === "M" && e.name === "thread_name") names.set(`${e.pid}:${e.tid}`, e.args.name);
  const byThread = new Map<string, any[]>();
  for (const e of trace.traceEvents) {
    if (e.ph !== "X" || !e.dur) continue;
    const key = `${e.pid}:${e.tid}`;
    if (names.get(key) !== "CrRendererMain") continue;
    (byThread.get(key) ?? byThread.set(key, []).get(key)!).push(e);
  }
  // The page's renderer is the busiest one.
  const events = [...byThread.values()].sort((a, b) => sum(b.map((e) => e.dur)) - sum(a.map((e) => e.dur)))[0] ?? [];
  events.sort((a, b) => a.ts - b.ts || b.dur - a.dur);
  const self = new Map<string, { self: number; count: number }>();
  const stack: { e: any; end: number; child: number }[] = [];
  const close = (until: number) => {
    while (stack.length && stack.at(-1)!.end <= until) {
      const top = stack.pop()!;
      const label = labelOf(top.e);
      const cur = self.get(label) ?? { self: 0, count: 0 };
      cur.self += Math.max(0, top.e.dur - top.child);
      cur.count++;
      self.set(label, cur);
      if (stack.length) stack.at(-1)!.child += top.e.dur;
    }
  };
  for (const e of events) {
    close(e.ts);
    stack.push({ e, end: e.ts + e.dur, child: 0 });
  }
  close(Infinity);
  const tasks = events.filter((e) => e.name === "RunTask" || e.name === "ThreadControllerImpl::RunTask");
  return {
    busy: sum(tasks.map((e) => e.dur)) / 1000,
    longTasks: tasks.filter((e) => e.dur > 50_000).map((e) => r1(e.dur / 1000)),
    top: [...self.entries()].sort((a, b) => b[1].self - a[1].self).slice(0, 18).map(([k, v]) => ({ what: k, ms: r1(v.self / 1000), count: v.count })),
  };
}
function labelOf(e: any): string {
  const d = e.args?.data ?? e.args?.beginData ?? {};
  const url = (d.url || d.scriptName || "").split("/").pop();
  if (["FunctionCall", "EvaluateScript", "v8.compile", "v8.callFunction", "TimerFire", "FireAnimationFrame", "EventDispatch"].includes(e.name))
    return `${e.name}${url ? ` ${url}` : ""}${d.functionName ? ` ${d.functionName}` : d.type ? ` ${d.type}` : ""}`;
  return e.name;
}

async function traced<T>(browser: Browser, page: Page, name: string, fn: () => Promise<T>) {
  if (!traceDir) return { value: await fn(), breakdown: undefined };
  await browser.startTracing(page, {
    categories: [
      "devtools.timeline",
      "disabled-by-default-devtools.timeline",
      "disabled-by-default-devtools.timeline.frame",
      "v8.execute",
      "blink.user_timing",
      "toplevel",
      "loading",
      ...(deep ? ["disabled-by-default-devtools.timeline.invalidationTracking", "disabled-by-default-devtools.timeline.stack"] : []),
    ],
  });
  const value = await fn();
  const buf = await browser.stopTracing();
  mkdirSync(traceDir, { recursive: true });
  writeFileSync(join(traceDir, `${name}.json`), buf);
  return { value, breakdown: mainThreadBreakdown(JSON.parse(buf.toString("utf8"))) };
}

async function load(browser: Browser, d: Device, trace: boolean) {
  const { ctx, page } = await open(browser, d);
  const t = trace ? traceDir : "";
  const { breakdown } = await (t ? traced(browser, page, `load-${d.name}`, () => go(page)) : go(page).then(() => ({ breakdown: undefined })));
  const P = await page.evaluate(() => (window as any).__perf);
  const nav = await page.evaluate(() => {
    const n = performance.getEntriesByType("navigation")[0] as PerformanceNavigationTiming;
    const res = performance.getEntriesByType("resource") as PerformanceResourceTiming[];
    return { dcl: n.domContentLoadedEventEnd, load: n.loadEventEnd, bytes: n.transferSize + res.reduce((a, r) => a + r.transferSize, 0), requests: res.length + 1 };
  });
  const fcp = P.paint.find((p: any) => p.name === "first-contentful-paint")?.start ?? NaN;
  const lcp = P.lcp.at(-1);
  const tbt = sum(P.long.filter((l: any) => l.start >= fcp).map((l: any) => Math.max(0, l.duration - 50)));
  await ctx.close();
  return {
    fcp: r1(fcp),
    lcp: r1(lcp?.start ?? NaN),
    lcpEl: lcp?.el,
    cls: Math.round(sum(P.shifts.filter((s: any) => !s.recent).map((s: any) => s.value)) * 1e4) / 1e4,
    shifts: P.shifts.filter((s: any) => s.value > 0.001).map((s: any) => `${r1(s.start)}ms ${s.value.toFixed(4)} ${s.nodes.join(",")}`),
    tbt: r1(tbt),
    long: P.long.map((l: any) => `${r1(l.start)}+${r1(l.duration)}`),
    dcl: r1(nav.dcl),
    loaded: r1(nav.load),
    kb: Math.round(nav.bytes / 1024),
    requests: nav.requests,
    breakdown,
  };
}
async function go(page: Page) {
  await page.goto(origin + "/", { waitUntil: "load" });
  await page.waitForTimeout(2500);
}

async function scroll(browser: Browser, d: Device, trace: boolean) {
  const { ctx, page } = await open(browser, d);
  await page.goto(origin + "/", { waitUntil: "load" });
  await page.waitForTimeout(1500);
  const height = await page.evaluate(() => document.documentElement.scrollHeight - innerHeight);
  const cdp = await ctx.newCDPSession(page);
  if (d.cpu > 1) await cdp.send("Emulation.setCPUThrottlingRate", { rate: d.cpu });
  await page.evaluate(() => {
    const P = (window as any).__perf;
    // Each figure's height before it mounts: a change once it does moves everything below it.
    P.heights = Object.fromEntries([...document.querySelectorAll<HTMLElement>("[data-fig]")].map((f) => [f.dataset.fig, f.offsetHeight]));
    P.frames = [];
    P.recording = true;
    P.mark = performance.now();
    let last = 0;
    const tick = (t: number) => {
      if (!P.recording) return;
      if (last) P.frames.push(t - last);
      last = t;
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
  const gesture = () =>
    cdp.send("Input.synthesizeScrollGesture", {
      x: Math.round(d.viewport.width / 2),
      y: Math.round(d.viewport.height * 0.6),
      yDistance: -height,
      speed: d.speed,
      gestureSourceType: d.touch ? "touch" : "mouse",
      preventFling: true,
    });
  const breakdown = trace ? (await traced(browser, page, `scroll-${d.name}`, gesture)).breakdown : (await gesture(), undefined);
  await page.waitForTimeout(300);
  const P = await page.evaluate(() => {
    const P = (window as any).__perf;
    P.recording = false;
    return {
      frames: P.frames,
      mark: P.mark,
      loaf: P.loaf.filter((l: any) => l.start >= P.mark),
      shifts: P.shifts.filter((s: any) => s.start >= P.mark),
      end: scrollY,
      height: document.documentElement.scrollHeight - innerHeight,
      grew: [...document.querySelectorAll<HTMLElement>("[data-fig]")]
        .map((f) => [f.dataset.fig, f.offsetHeight - (P.heights[f.dataset.fig!] ?? 0)] as const)
        .filter(([, d]) => Math.abs(d) >= 1)
        .map(([n, d]) => `${n} ${d > 0 ? "+" : ""}${d}px`),
    };
  });
  await ctx.close();
  const f: number[] = P.frames;
  // Frames are paced to the display; anything past 1.5 intervals means at least one missed.
  const interval = q(f, 50);
  const scripts = new Map<string, number>();
  for (const l of P.loaf) for (const s of l.scripts) scripts.set(`${s.invoker} ← ${s.source}`, (scripts.get(`${s.invoker} ← ${s.source}`) ?? 0) + s.duration);
  return {
    frames: f.length,
    p50: r1(interval),
    p95: r1(q(f, 95)),
    p99: r1(q(f, 99)),
    max: r1(Math.max(...f)),
    missed: f.filter((x) => x > interval * 1.5).length,
    missedPct: r1((f.filter((x) => x > interval * 1.5).length / f.length) * 100),
    over50: f.filter((x) => x > 50).length,
    loaf: P.loaf.length,
    loafMs: r1(sum(P.loaf.map((l: any) => l.duration))),
    loafTop: [...scripts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8).map(([k, v]) => `${r1(v)}ms ${k}`),
    cls: Math.round(sum(P.shifts.filter((s: any) => !s.recent).map((s: any) => s.value)) * 1e4) / 1e4,
    // Against the page's height at the end: a page that grew while it scrolled was not scrolled to its end.
    reachedEnd: Math.abs(P.end - P.height) < 4,
    /** Where the scroll stopped, the height it was asked to cover, and the height at the end. */
    travel: `${Math.round(P.end)} of ${height} (page now ${P.height})`,
    grew: P.grew as string[],
    breakdown,
  };
}

async function idle(browser: Browser, d: Device) {
  const { ctx, page } = await open(browser, d);
  await page.goto(origin + "/", { waitUntil: "load" });
  await page.waitForTimeout(3000);
  const cdp = await ctx.newCDPSession(page);
  await cdp.send("Performance.enable");
  const busy = async () => {
    const m = ((await cdp.send("Performance.getMetrics")) as { metrics: { name: string; value: number }[] }).metrics;
    const g = (n: string) => m.find((x) => x.name === n)?.value ?? 0;
    return g("TaskDuration") * 1000;
  };
  const top0 = await busy();
  await page.waitForTimeout(5000);
  const atTop = (await busy()) - top0;
  await page.evaluate(() => scrollTo({ top: document.documentElement.scrollHeight, behavior: "instant" as ScrollBehavior }));
  await page.waitForTimeout(3000);
  const bot0 = await busy();
  await page.waitForTimeout(5000);
  const atBottom = (await busy()) - bot0;
  await ctx.close();
  return { topMsPerSec: r1(atTop / 5), bottomMsPerSec: r1(atBottom / 5) };
}

const browser = await chromium.launch({ channel: "chrome", headless: true });
const report: Record<string, unknown> = { origin, runs, when: new Date().toISOString() };
for (const d of DEVICES) {
  const loads = [];
  for (let i = 0; i < runs; i++) loads.push(await load(browser, d, Boolean(traceDir) && i === 0));
  const scrolls = [];
  for (let i = 0; i < runs; i++) scrolls.push(await scroll(browser, d, Boolean(traceDir) && i === 0));
  const idles = [await idle(browser, d)];
  const med = (xs: number[]) => q(xs, 50);
  report[d.name] = { loads, scrolls, idles };
  console.log(`\n== ${d.name} (${d.viewport.width}×${d.viewport.height} @${d.dpr}x, CPU ÷${d.cpu}), ${runs} runs, medians`);
  console.log(
    `load   FCP ${med(loads.map((l) => l.fcp))} ms · LCP ${med(loads.map((l) => l.lcp))} ms (${loads[0]!.lcpEl}) · CLS ${med(loads.map((l) => l.cls))} · TBT ${med(loads.map((l) => l.tbt))} ms · ${loads[0]!.kb} KB in ${loads[0]!.requests} requests`,
  );
  for (const l of loads.slice(0, 1)) {
    if (l.shifts.length) console.log(`       shifts: ${l.shifts.join(" | ")}`);
    if (l.long.length) console.log(`       long tasks: ${l.long.join(", ")}`);
  }
  console.log(
    `scroll frame p50 ${med(scrolls.map((s) => s.p50))} · p95 ${med(scrolls.map((s) => s.p95))} · p99 ${med(scrolls.map((s) => s.p99))} · max ${med(scrolls.map((s) => s.max))} ms · missed ${med(scrolls.map((s) => s.missedPct))}% · >50ms ${med(scrolls.map((s) => s.over50))} · LoAF ${med(scrolls.map((s) => s.loaf))} (${med(scrolls.map((s) => s.loafMs))} ms) · CLS ${med(scrolls.map((s) => s.cls))} · reached end ${scrolls.every((s) => s.reachedEnd)}`,
  );
  console.log(`       per run missed%: ${scrolls.map((s) => s.missedPct).join(", ")} · p99: ${scrolls.map((s) => s.p99).join(", ")} · travel: ${scrolls.map((s) => s.travel).join("; ")}`);
  for (const line of scrolls[0]!.loafTop) console.log(`       ${line}`);
  console.log(`       figures that changed height on mounting: ${scrolls[0]!.grew.join(", ") || "none"}`);
  console.log(`idle   main thread ${idles[0]!.topMsPerSec} ms/s at the top, ${idles[0]!.bottomMsPerSec} ms/s at the bottom`);
  for (const [kind, b] of [
    ["load", loads[0]!.breakdown],
    ["scroll", scrolls[0]!.breakdown],
  ] as const) {
    if (!b) continue;
    console.log(`trace  ${kind}: main thread busy ${r1(b.busy)} ms; tasks over 50 ms: ${b.longTasks.join(", ") || "none"}`);
    for (const t of b.top) console.log(`       ${String(t.ms).padStart(8)} ms  ×${String(t.count).padEnd(6)} ${t.what}`);
  }
}
await browser.close();
if (traceDir) writeFileSync(join(traceDir, "report.json"), JSON.stringify(report, null, 1));
