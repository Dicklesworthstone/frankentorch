/**
 * `bun run build`: the site in out/. Pages are rendered here; the facts are read from the repository;
 * the engine runs here too, so the page opens on results it computed rather than numbers typed in.
 */
import { cpSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { draws, request as parityRequest, revive, type Engine } from "./casebook";
import { DATASETS, DEFAULT, pack, points, request as trainRequest, type Points } from "./datasets";
import { load as loadDigits } from "./digits";
import {
  FILTER_FIRST,
  PYTORCH_CHECK,
  RACE_FIRST,
  SCHEDULES,
  SURFACES,
  digitsRequest,
  filterRequest,
  mosaic,
  newtonRequest,
  packDigits,
  raceRequest,
  scheduleDetail,
  schedulesRequest,
  type DigitsRun,
  type FilterData,
  type FilterImage,
  type FilterRun,
  type NewtonRun,
  type Picture,
  type Prediction,
  type RaceRun,
  type ScheduleDetail,
  type ScheduleRun,
  type Surface,
} from "./labs";
import { load as loadMascot } from "./mascot";
import * as facts from "./facts";
import { guide, missing } from "./guide";
import { home, homeNav } from "./home";
import { origin, shell, type Shell } from "./layout";
import { cratesStamp } from "./stamp";
import { runWasi } from "./wasi";

const root = resolve(import.meta.dir, "..");
const out = join(root, "out");
mkdirSync(out, { recursive: true });

function emit(path: string, data: string | Uint8Array) {
  const dest = join(out, path);
  mkdirSync(dirname(dest), { recursive: true });
  writeFileSync(dest, data);
}
const hash = (data: string | Uint8Array) => Bun.hash(data).toString(16).padStart(16, "0").slice(0, 10);
const versions = new Map<string, string>();
/** Files moved under a hashed name (the fonts), by the address the sources use for them. */
const renamed = new Map<string, string>();
/**
 * The address to use for a file in out/: its hashed name if it has one, or the path with its content
 * hash as a query, so that a deploy never mixes two versions.
 */
function asset(file: string) {
  const moved = renamed.get(file);
  if (moved) return moved;
  if (!versions.has(file)) versions.set(file, `${file}?v=${hash(readFileSync(join(out, file)))}`);
  return versions.get(file)!;
}
/** Emits data under a name that carries its hash, and returns the address. Anything under /assets/ is cached for good. */
function hashed(name: string, ext: string, data: string | Uint8Array) {
  const path = `/assets/${name}-${hash(data)}.${ext}`;
  emit(path, data);
  return path;
}

/* ---------- The engine, run here first ---------- */
const wasmPath = join(root, "engine/dist/ft-web.wasm");
if (!existsSync(wasmPath)) throw Error("engine/dist/ft-web.wasm is missing; run `bun run engine`");
const wasm = readFileSync(wasmPath);
const module = new WebAssembly.Module(wasm);
// The engine and the examples' output each record the state of the crates they were made from. Other
// work lands in the crates often, so a mismatch is a warning, not a stop: the page still shows real
// output, only from an earlier state of the code.
{
  const now = cratesStamp();
  const stale = (what: string, stamp: string, fix: string) =>
    stamp !== now && console.warn(`Warning: ${what} came from crates ${stamp || "(not recorded)"}; they are now ${now}. Run \`${fix}\` to refresh it.`);
  const engineStamp = join(root, "engine/dist/ft-web.stamp");
  stale("engine/dist/ft-web.wasm", existsSync(engineStamp) ? readFileSync(engineStamp, "utf8").trim() : "", "bun run engine");
  const sources = join(root, "engine/examples/out/sources.json");
  stale("engine/examples/out", existsSync(sources) ? ((JSON.parse(readFileSync(sources, "utf8")) as { crates?: string }).crates ?? "") : "", "bun run examples");
}
async function engine<T>(req: object): Promise<T> {
  const res = JSON.parse(await runWasi(module, JSON.stringify(req)));
  if (res.error) throw Error(`engine ${(req as { op: string }).op}: ${res.error}`);
  return res as T;
}
const t0 = performance.now();
// Every browser trains on these exact points (see `request` in datasets.ts), and so does this build.
const sets = Object.fromEntries(DATASETS.map(([d]) => [d, points(d)])) as Record<string, Points>;
const first = pack(await engine(trainRequest(DEFAULT, sets[DEFAULT.dataset]!)));
const tape = await engine<Record<string, unknown>>({ op: "tape" });
const buildDraws = draws(20261204);
const rawParity = await engine<Record<string, (number | string)[]>>(parityRequest(buildDraws));
const parityResult = Object.fromEntries(
  Object.entries(rawParity).map(([k, v]) => [k, k === "zero_grad_bits" ? v : revive(v)]),
) as unknown as Engine;
const inplace = await engine<import("./chapters/guards").Inplace>({ op: "inplace" });
// The lab: a classifier trained on the real handwriting, and Newton against gradient descent on both surfaces.
const digits = loadDigits();
const digitsRun = await engine<DigitsRun>(digitsRequest(digits.train, digits.test));
const sample = await engine<Prediction>({ op: "digits_predict", weights: digitsRun.weights, image: digits.test.x.slice(0, 64) });
const newtonRuns = Object.fromEntries(
  await Promise.all((Object.keys(SURFACES) as Surface[]).map(async (s) => [s, await engine<NewtonRun>(newtonRequest(s))] as const)),
) as Record<Surface, NewtonRun>;
// Every optimizer racing on the first surface; the filter lab's first picture and kernel; every scheduler.
const raceRun = await engine<RaceRun>(raceRequest(RACE_FIRST));
const pictures: Record<FilterImage, Picture> = { digits: mosaic(digits.test), mascot: loadMascot() };
const filterRun = await engine<FilterRun>(filterRequest(pictures[FILTER_FIRST.image], FILTER_FIRST.kernel));
const schedulesRun = await engine<ScheduleRun>(schedulesRequest());
// Each schedule's detail at its longest over every period the slider can set (the numbers in a call grow
// and shrink with the period), so the figure keeps room for whichever is shown: about 0.7 s of engine time.
const scheduleRoom = new Map<string, ScheduleDetail>();
for (let period = SCHEDULES.min; period <= SCHEDULES.max; period++) {
  const run = period === schedulesRun.period ? schedulesRun : await engine<ScheduleRun>(schedulesRequest(period));
  for (const s of run.schedules) {
    const now = scheduleDetail(s);
    const kept = scheduleRoom.get(s.name);
    if (!kept) scheduleRoom.set(s.name, now);
    else for (const k of ["peak", "code", "note"] as const) if (now[k].length > kept[k].length) kept[k] = now[k];
  }
}
// The page says every optimizer and every scheduler in ft-optim runs live; the build stops if ft-optim
// gains one the race or the schedules don't run.
for (const [what, ran, all] of [
  ["optimizers in the race", raceRun.racers.map((r) => r.name), facts.optimizers],
  ["schedulers", schedulesRun.schedules.map((s) => s.name), facts.schedulers],
] as const)
  if ([...ran].sort().join() !== [...all].sort().join())
    throw Error(`The engine runs ${what} ${[...ran].sort().join(", ")}, but ft-optim has ${[...all].sort().join(", ")}; update RACERS in labs.ts or SCHEDULERS in the engine.`);
console.log(`Engine ran ${9 + Object.keys(newtonRuns).length + (SCHEDULES.max - SCHEDULES.min)} requests in ${(performance.now() - t0).toFixed(0)} ms.`);
const filterData: FilterData = {
  pictures: Object.fromEntries(
    Object.entries(pictures).map(([k, p]) => [k, { width: p.width, height: p.height, pixels: Buffer.from(p.pixels).toString("base64") }]),
  ) as FilterData["pictures"],
  run: filterRun,
};

/* ---------- Scripts ---------- */
const bundle = await Bun.build({
  entrypoints: [join(root, "src/client/home.ts"), join(root, "src/client/worker.ts")],
  target: "browser",
  format: "esm",
  splitting: true,
  // FT_PROFILE=1 keeps function names, so a profile of the page names the code it spent time in.
  minify: process.env.FT_PROFILE !== "1",
  naming: { entry: "[name]-[hash].[ext]", chunk: "[name]-[hash].[ext]" },
});
if (!bundle.success) throw new AggregateError(bundle.logs, "The client did not bundle");
const entries: Record<string, string> = {};
for (const file of bundle.outputs) {
  const path = `/assets/${file.path.replace(/^\.?\//, "")}`;
  if (file.kind === "entry-point") entries[path.includes("/worker-") ? "worker" : "home"] = path;
  emit(path, new Uint8Array(await file.arrayBuffer()));
}

const lastLoss = Number(first.losses.at(-1));
const config = {
  wasm: hashed("ft-web", "wasm", wasm),
  worker: entries.worker,
  run: hashed("run", "json", JSON.stringify(first)),
  points: hashed("points", "json", JSON.stringify(sets)),
  names: hashed("names", "json", JSON.stringify(facts.lookupNames)),
  digits: hashed("digits", "json", JSON.stringify({ train: packDigits(digits.train), test: packDigits(digits.test) })),
  lab: hashed("lab", "json", JSON.stringify({ ...digitsRun, safetensors: undefined, onnx: undefined })),
  newton: hashed("newton", "json", JSON.stringify(newtonRuns)),
  race: hashed("race", "json", JSON.stringify(raceRun)),
  filter: hashed("filter", "json", JSON.stringify(filterData)),
};
// The recorded network as the two files the lab offers, so the downloads work before any script runs.
const labFiles = {
  safetensors: hashed("frankentorch-digits", "safetensors", Buffer.from(digitsRun.safetensors, "base64")),
  onnx: hashed("frankentorch-digits", "onnx", Buffer.from(digitsRun.onnx, "base64")),
};
// The page says PyTorch reads this network as the engine does; that was checked for these weights only.
// The check runs on the files just written, so they are written before the build stops for a new network.
if (digitsRun.fingerprint !== PYTORCH_CHECK.fingerprint)
  throw Error(
    `The lab's network is now ${digitsRun.fingerprint}, not ${PYTORCH_CHECK.fingerprint}, the one checked in PyTorch. Run tools/check_pytorch.py on the files this build just wrote (${config.lab}, ${labFiles.safetensors}, ${labFiles.onnx}), and update PYTORCH_CHECK in labs.ts.`,
  );

/* ---------- Files, before the pages that point at them ---------- */
cpSync(join(root, "static"), out, { recursive: true });
if (existsSync(join(root, "media"))) cpSync(join(root, "media"), join(out, "media"), { recursive: true });
// The fonts get hashed names under /assets/, so browsers can keep them for good; the stylesheet is rewritten to match.
for (const [font, pkg, file] of [
  ["inter-latin", "inter", "inter-latin-opsz-normal"],
  ["inter-greek", "inter", "inter-greek-opsz-normal"],
  ["mono-latin", "jetbrains-mono", "jetbrains-mono-latin-wght-normal"],
  ["mono-greek", "jetbrains-mono", "jetbrains-mono-greek-wght-normal"],
] as const) {
  const dir = join(root, "node_modules/@fontsource-variable", pkg);
  renamed.set(`/fonts/${font}.woff2`, hashed(font, "woff2", readFileSync(join(dir, "files", `${file}.woff2`))));
  emit(`fonts/${pkg}-license.txt`, readFileSync(join(dir, "LICENSE")));
}
let css = readFileSync(join(out, "site.css"), "utf8");
for (const [from, to] of renamed) {
  if (!css.includes(`url(${from})`)) throw Error(`site.css no longer loads ${from}; update the font list in build.ts`);
  css = css.replaceAll(`url(${from})`, `url(${to})`);
}
emit("site.css", css);
emit("sitemap.xml", `<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${["/", "/start/"].map((p) => `<url><loc>${origin}${p}</loc></url>`).join("")}</urlset>`);
emit("robots.txt", `User-agent: *\nAllow: /\nSitemap: ${origin}/sitemap.xml\n`);
// worker.js sets the caching: only a successful answer under /assets/ is kept for good. A rule here would
// also apply to a 404 there, and a browser would keep that for a year.
emit("_headers", "# Caching is set in worker.js.\n");

/* ---------- Pages ---------- */
/** A page's share images, drawn by `bun run stills`, each address carrying its file's hash. */
const SHARE_ALT = {
  home: "FrankenTorch: Gradients that show their work. A trained decision field in orange and teal, with its loss, accuracy and weights fingerprint, beside the headline.",
  start: "FrankenTorch, Get started: from Cargo.toml to a trained model. The dependencies, the training loop and what it printed.",
};
const share = (name: keyof typeof SHARE_ALT): Shell["share"] => {
  const at = (kind: "og" | "x") => {
    const path = `/media/share/${name}-${kind}.jpg`;
    const disk = join(root, path);
    return existsSync(disk) ? `${path}?v=${hash(readFileSync(disk))}` : path;
  };
  return { og: at("og"), x: at("x"), alt: SHARE_ALT[name] };
};
const page = (o: Omit<Shell, "version">) => emit(`${o.path}index.html`, shell({ ...o, version: asset }));
// The class is set before the first paint, so content waits for its entrance only where scripts run.
const js = `<script>document.documentElement.classList.add("js")</script>`;
page({
  path: "/",
  share: share("home"),
  title: "FrankenTorch · PyTorch's API in Rust, with gradients that show their work",
  body: home({
    engineBytes: wasm.length,
    first: { fingerprint: first.fingerprint, accuracy: first.accuracy.at(-1)!, loss: lastLoss.toFixed(4), parameters: first.parameters },
    casebook: { engine: parityResult, draws: buildDraws },
    tape,
    inplace,
    lab: { digits: digitsRun, test: digits.test, trainCount: digits.train.y.length, newton: newtonRuns, files: labFiles, sample, race: raceRun, filter: filterRun, schedules: schedulesRun, scheduleRoom: [...scheduleRoom.values()] },
  }),
  nav: homeNav,
  head: `${js}<link rel="stylesheet" href="${asset("/home.css")}"><link rel="modulepreload" href="${entries.home}"><script type="application/json" id="ft-config">${JSON.stringify(config)}</script><script type="module" src="${entries.home}" onerror="document.documentElement.classList.remove('js')"></script>`,
});
page({
  path: "/start/",
  share: share("start"),
  title: "Get started",
  description: "Install FrankenTorch, compute a gradient, train a network, save it as safetensors and read the backward report. Each example is a complete program, shown with what it printed.",
  body: guide,
  head: js,
  solid: true,
});
emit("404.html", shell({ path: "/404/", share: share("home"), title: "Page not found", body: missing, head: js, solid: true, missing: true, version: asset }));

console.log(
  `Built at ${facts.head}: ${facts.apiMethods.length} methods, ${facts.modules.length} modules, engine ${(wasm.length / 1e6).toFixed(1)} MB, first run ${first.fingerprint} (accuracy ${first.accuracy.at(-1)}).`,
);
