/**
 * The lab's settings and the requests it sends the engine, shared by the build (which records a run of
 * each), the page (which runs them again) and the tests. Nothing here touches the filesystem.
 */

/* ---------- Digits ---------- */

export interface Digits {
  /** Row-major 8 × 8 pixel counts, 0 to 16, 64 per digit. */
  x: number[];
  y: number[];
}

/** A 64 → 32 → 10 network, Adam at 0.01, 200 full-batch steps: about a second in a browser. */
export const DIGITS = { hidden: 32, steps: 200, lr: 0.01, every: 10, seed: 7 } as const;

export const digitsRequest = (train: Digits, test: Digits) => ({
  op: "digits_train",
  train_x: train.x,
  train_y: train.y,
  test_x: test.x,
  test_y: test.y,
  ...DIGITS,
});

export interface Weight {
  name: string;
  shape: number[];
  values: (number | string)[];
}

export interface DigitsRun {
  losses: (number | string)[];
  curve: { step: number; train: number; test: number }[];
  /** Rows are the true digit, columns the network's answer, over the test set. */
  confusion: number[][];
  /** The network's answer for each test digit, in order. */
  predicted: number[];
  hidden: number;
  parameters: number;
  weights: Weight[];
  fingerprint: string;
  /** The trained network as files, base64: safetensors with PyTorch's keys, and ONNX. */
  safetensors: string;
  onnx: string;
}

/**
 * The network the build trains, checked in real PyTorch and onnxruntime by tools/check_pytorch.py on
 * 2026-12-04. The build stops if its weights stop matching this fingerprint: run the check again and
 * update this record.
 */
export const PYTORCH_CHECK = { fingerprint: "b808e75f6938cdc3", torch: "2.15", onnxruntime: "1.32", agree: 1797, gap: "1e-14" } as const;

export interface Prediction {
  probs: (number | string)[];
  top: number;
  /** d(winning logit)/d(pixel), one per pixel of the 8 × 8 input. */
  saliency: (number | string)[];
}

/** Digits for the page: one byte a pixel in base64, exactly the dataset's values, and the labels as a string. */
export function packDigits(d: Digits): { x: string; y: string } {
  let s = "";
  for (const v of d.x) s += String.fromCharCode(v);
  return { x: btoa(s), y: d.y.join("") };
}

export function unpackDigits(p: { x: string; y: string }): Digits {
  const s = atob(p.x);
  const x = new Array<number>(s.length);
  for (let i = 0; i < s.length; i++) x[i] = s.charCodeAt(i);
  return { x, y: [...p.y].map(Number) };
}

export const pct = (v: number) => `${(Math.round(v * 1000) / 10).toFixed(1)}%`;
/**
 * A count as en-US writes it, "3,823": for a whole number from 0 up, the text `toLocaleString("en-US")`
 * gives, made without it. Its first call in a page sets up the locale's number formatting, which holds a
 * phone's main thread for about 50 ms, and a figure would pay that as it comes into view mid-scroll.
 * Anything else is left to it.
 */
export const fmt = (n: number) => (Number.isSafeInteger(n) && (n > 0 || Object.is(n, 0)) ? String(n).replace(/\B(?=(\d{3})+$)/g, ",") : n.toLocaleString("en-US"));

/**
 * What the digits lab's status line and time readout say. The page writes these; the build writes the first
 * and keeps room for the longest of the rest (`sized` in parts.ts), so neither changes height on a run.
 */
export const DIGITS_SAY = {
  /** `fp` is markup: the build marks the fingerprint so a retrain can rewrite it. */
  recorded: (fp: string) => `Trained when this site was built, by the same engine. Weights fingerprint ${fp}.`,
  training: (count: number) => `Training on ${fmt(count)} digits in this tab…`,
  done: (n: number, ms: number, same: boolean) =>
    `<b>Run ${n}</b>: ${fmt(Math.round(ms))} ms in this tab. ${same ? `<span class="same">Weights identical to the ones the build trained, bit for bit.</span>` : `<span class="diff">The weights differ from the build's.</span>`}`,
  failed: (problem: string) => `${problem} Press the button to try again.`,
  unloaded: (problem: string) => `${problem} Reloading the page usually brings it back.`,
  /** Under the time: the build's run, then one trained in this tab. */
  steps: `${DIGITS.steps} steps of Adam`,
  stepsHere: `${DIGITS.steps} steps of Adam, in this tab`,
  /** Over the test digits a square of the matrix lists, of which the first `PICKED` are shown. */
  picked: (written: number, read: number, n: number) =>
    `Written ${written}, read ${read}: ${fmt(n)} test digit${n === 1 ? "" : "s"}${n > PICKED ? `, the first ${PICKED} here` : ""}. Press one to put it on the pad.`,
};
/** How many of a square's test digits the matrix shows. */
export const PICKED = 24;

/** The digits read-out with nothing read: the page clears to this when it mounts, and the build writes it. */
export const UNREAD = { top: "·", conf: "Draw a digit" } as const;

/** Train and test accuracy over the run, as two lines from 80% to 100%; the page redraws it after a new run. */
export function accuracyCurve(run: Pick<DigitsRun, "curve">) {
  const steps = run.curve.at(-1)?.step || 1;
  // The interesting part is 80% to 100%; below that the lines run along the floor.
  const y = (v: number) => (4 + (1 - Math.max(0, (v - 0.8) / 0.2)) * 92).toFixed(1);
  const line = (k: "train" | "test") => run.curve.map((c, i) => `${i ? "L" : "M"}${((c.step / steps) * 300).toFixed(1)} ${y(c[k])}`).join("");
  return `<svg class="acc-curve" viewBox="0 0 300 100" preserveAspectRatio="none" aria-hidden="true"><path class="grid-l" d="M0 4H300M0 50H300M0 96H300"/><path class="train" d="${line("train")}"/><path class="test" d="${line("test")}"/></svg>`;
}

/** The test set's confusion matrix: rows are the true digit, columns the answer. A square lists its digits. */
export function confusionGrid(run: Pick<DigitsRun, "confusion">) {
  const max = Math.max(...run.confusion.flat());
  const cells = run.confusion
    .map((row, t) =>
      row
        .map((n, p) => {
          const level = n ? Math.max(0.1, Math.sqrt(n / max)) : 0;
          const label = `${n} ${t === p ? `${t}s read correctly` : `${t}s read as ${p}`}`;
          return n
            ? `<button type="button" class="cm-cell${t === p ? " hit" : " miss"}${level > 0.75 ? " hot" : ""}" data-t="${t}" data-p="${p}" style="--a:${level.toFixed(3)}" aria-label="${label}">${n}</button>`
            : `<span class="cm-cell" aria-hidden="true"></span>`;
        })
        .join(""),
    )
    .join("");
  const axis = Array.from({ length: 10 }, (_, i) => `<span>${i}</span>`).join("");
  return `<div class="cm"><div class="cm-top" aria-hidden="true">${axis}</div><div class="cm-side" aria-hidden="true">${axis}</div><div class="cm-grid">${cells}</div></div>`;
}

/* ---------- Newton against gradient descent ---------- */

export type Surface = "rosenbrock" | "bowl";

export const SURFACES: Record<Surface, { label: string; formula: string; window: [number, number, number, number]; start: [number, number]; min: [number, number]; lr: number }> = {
  rosenbrock: { label: "Banana valley", formula: "(1 − a)² + 100 (b − a²)²", window: [-2, 2, -1, 3], start: [-1.2, 1], min: [1, 1], lr: 0.001 },
  // Square, as the banana valley's and the race's bowl, so switching surfaces keeps the plot's size.
  bowl: { label: "Narrow bowl", formula: "(a² + 25 b²) / 2", window: [-3, 3, -3, 3], start: [-2.5, 1], min: [0, 0], lr: 0.07 },
};
export const GD_STEPS = 2000;

export const newtonRequest = (surface: Surface, start: [number, number] = SURFACES[surface].start) => ({
  op: "newton",
  surface,
  start,
  window: SURFACES[surface].window,
  lr: SURFACES[surface].lr,
  gd_steps: GD_STEPS,
  newton_steps: 30,
  grid: 96,
});

export interface NewtonRun {
  surface: Surface;
  lr: number;
  /** [a, b, f] along gradient descent: every step for the first hundred, then every tenth. */
  gd: [number, number, number][];
  gd_steps: number;
  newton: { at: [number, number]; f: number; grad: [number, number]; hessian: number[] }[];
  stopped: string | null;
  grid: number;
  window: [number, number, number, number];
  /** f over the window, row by row from the top. */
  field: (number | string)[];
}

const n = (v: number | string) => (typeof v === "number" ? v : Number(v));
/** A small number the way the readouts write it: 2.1e-5, or 0.031 from 0.01 up. */
export const sci = (v: number | string) => {
  const x = n(v);
  if (!Number.isFinite(x)) return Number.isNaN(x) ? "NaN" : x > 0 ? "∞" : "−∞";
  if (x === 0) return "0";
  return Math.abs(x) >= 0.01 && Math.abs(x) < 1000 ? String(Number(x.toPrecision(2))) : x.toExponential(1);
};
/** A number in prose, with a real minus sign. */
const signed = (v: string) => v.replace(/^-/, "−");

/* ---------- The optimizer race ---------- */

export type RaceSurface = Surface | "himmelblau";

/** The race's surfaces: square windows, so switching keeps the plot's size. */
export const RACE_SURFACES: Record<RaceSurface, { label: string; formula: string; window: [number, number, number, number]; start: [number, number]; minima: [number, number][] }> = {
  himmelblau: {
    label: "Four valleys",
    formula: "(a² + b − 11)² + (a + b² − 7)²",
    window: [-5, 5, -5, 5],
    start: [-0.3, -0.6],
    minima: [
      [3, 2],
      [-2.805118, 3.131312],
      [-3.77931, -3.283186],
      [3.584428, -1.848126],
    ],
  },
  rosenbrock: { label: "Banana valley", formula: SURFACES.rosenbrock.formula, window: [-2, 2, -1, 3], start: [-1.2, 1], minima: [[1, 1]] },
  bowl: { label: "Narrow bowl", formula: SURFACES.bowl.formula, window: [-3, 3, -3, 3], start: [-2.5, 1], minima: [[0, 0]] },
};
/** The surface the race opens on. */
export const RACE_FIRST: RaceSurface = "himmelblau";
/** Steps each optimizer gets, and the loss that counts as the finish line. */
export const RACE = { steps: 400, target: 1e-4, grid: 72 } as const;

export type Family = "momentum" | "adam" | "rates" | "curvature";
export const FAMILIES: [Family, string][] = [
  ["curvature", "Curvature and sign"],
  ["adam", "Adam and kin"],
  ["rates", "Per-coordinate rates"],
  ["momentum", "Momentum"],
];

/**
 * Every optimizer in ft-optim, with the step size it races at on each surface: for each one, the best of
 * a sweep of step sizes (1, 2 and 5 in each decade, 0.001 to 2) on that surface from the default start, run
 * by this engine and ranked as `standings` ranks the board. Everything else is
 * PyTorch's default, except SGD's momentum of 0.9 and LBFGS, which the engine runs one iteration a step
 * (PyTorch's default is 20) with ft-optim's default strong-Wolfe line search (PyTorch's default has none).
 */
export const RACERS: { name: string; family: Family; colour: string; lr: Record<RaceSurface, number> }[] = [
  { name: "LBFGS", family: "curvature", colour: "#ff6fb5", lr: { himmelblau: 0.1, rosenbrock: 0.5, bowl: 1 } },
  { name: "Rprop", family: "curvature", colour: "#fb7185", lr: { himmelblau: 0.2, rosenbrock: 0.002, bowl: 1 } },
  { name: "Adam", family: "adam", colour: "#ff8a2b", lr: { himmelblau: 0.5, rosenbrock: 1, bowl: 0.2 } },
  { name: "AdamW", family: "adam", colour: "#ffb15e", lr: { himmelblau: 2, rosenbrock: 0.2, bowl: 2 } },
  { name: "NAdam", family: "adam", colour: "#ffd166", lr: { himmelblau: 0.5, rosenbrock: 0.1, bowl: 1 } },
  { name: "RAdam", family: "adam", colour: "#ff5f3a", lr: { himmelblau: 0.1, rosenbrock: 0.005, bowl: 0.1 } },
  { name: "Adamax", family: "adam", colour: "#f4a261", lr: { himmelblau: 2, rosenbrock: 1, bowl: 2 } },
  { name: "SparseAdam", family: "adam", colour: "#e9c46a", lr: { himmelblau: 0.5, rosenbrock: 1, bowl: 0.2 } },
  { name: "RMSprop", family: "rates", colour: "#6cc8f7", lr: { himmelblau: 0.2, rosenbrock: 0.2, bowl: 2 } },
  { name: "Adagrad", family: "rates", colour: "#93b4ff", lr: { himmelblau: 2, rosenbrock: 2, bowl: 2 } },
  { name: "Adadelta", family: "rates", colour: "#4fd1ff", lr: { himmelblau: 1, rosenbrock: 2, bowl: 2 } },
  { name: "Adafactor", family: "rates", colour: "#b9a8ff", lr: { himmelblau: 0.5, rosenbrock: 1, bowl: 1 } },
  { name: "SGD", family: "momentum", colour: "#2fd3b0", lr: { himmelblau: 0.02, rosenbrock: 0.002, bowl: 0.05 } },
  { name: "ASGD", family: "momentum", colour: "#a6e34a", lr: { himmelblau: 0.02, rosenbrock: 0.005, bowl: 0.05 } },
  { name: "Muon", family: "momentum", colour: "#8eeed6", lr: { himmelblau: 0.05, rosenbrock: 0.02, bowl: 0.2 } },
];
export const racerOf = (name: string) => RACERS.find((r) => r.name === name)!;

export const raceRequest = (surface: RaceSurface, start: [number, number] = RACE_SURFACES[surface].start, grid: number = RACE.grid) => ({
  op: "race",
  surface,
  start,
  steps: RACE.steps,
  target: RACE.target,
  window: RACE_SURFACES[surface].window,
  grid,
  racers: RACERS.map((r) => ({ name: r.name, lr: r.lr[surface] })),
});

export interface Racer {
  name: string;
  lr: number;
  /** [a, b, f] before each step, to five figures, up to and including the first entry whose f is not finite. */
  path: (number | string)[];
  /** The first step at which f is under the target, if any. */
  reached: number | null;
  last: number | string;
  best: number | string;
  evals: number;
  stopped: string | null;
}
export interface RaceRun {
  surface: RaceSurface;
  start: [number, number];
  steps: number;
  target: number;
  racers: Racer[];
  grid: number;
  window: [number, number, number, number];
  /** f over the window, row by row from the top; empty when the request asked for none. */
  field: (number | string)[];
  fingerprint: string;
}

/** The finishing order: first past the line by step, then the rest by where they ended. */
export function standings(run: Pick<RaceRun, "racers">) {
  return [...run.racers].sort((x, y) =>
    x.reached !== null && y.reached !== null
      ? x.reached - y.reached || n(x.best) - n(y.best)
      : x.reached !== null
        ? -1
        : y.reached !== null
          ? 1
          : (Number.isFinite(n(x.last)) ? n(x.last) : Infinity) - (Number.isFinite(n(y.last)) ? n(y.last) : Infinity),
  );
}

/** How far a racer has come, 0 to 1: the share of the way from f at the start to the target, on a log scale. */
export function progress(f0: number, best: number, target: number) {
  if (!(f0 > target)) return 1;
  if (!Number.isFinite(best) || best >= f0) return 0;
  return Math.min(1, Math.log(f0 / best) / Math.log(f0 / target));
}
/** A count of steps: "1 step", "23 steps". A start clicked next to a valley can finish in one. */
const stepCount = (k: number) => `${fmt(k)} step${k === 1 ? "" : "s"}`;
export const raceResult = (r: Racer) => (r.reached !== null ? stepCount(r.reached) : `f ${sci(r.last)}`);
/** The board's rows, in finishing order, each at its finish. The build writes them and the page rewrites them for each run. */
export function raceRows(run: RaceRun) {
  return standings(run)
    .map((r, i) => {
      const f0 = n(r.path[2]!);
      const p = progress(f0, n(r.best), run.target);
      const lr = `lr ${r.lr}`;
      // The button is named by what it shows, so speech input can say it; the rest is screen-reader text.
      const detail = `${["st", "nd", "rd"][i] ?? "th"} place, ${r.reached !== null ? `under the line in ${stepCount(r.reached)}` : `ended at f = ${sci(r.last)}`}. Show its path alone.`;
      return `<li style="--c:${racerOf(r.name).colour}" data-name="${r.name}"${r.reached !== null ? " data-in" : ""}><button type="button" aria-pressed="false"><span class="rk">${i + 1}</span><span class="nm"><b>${r.name}</b><small>${lr}</small></span><span class="tr" aria-hidden="true"><i style="transform:scaleX(${p.toFixed(4)})"></i></span><span class="rs">${raceResult(r)}</span><span class="sr">: ${i + 1}${detail}</span></button></li>`;
    })
    .join("");
}
/** The sentence under the board: who won, and how many crossed the line. */
export function raceSummary(run: RaceRun) {
  const order = standings(run);
  const done = order.filter((r) => r.reached !== null).length;
  const top = order[0]!;
  return top.reached !== null ? RACE_SAY.won(top.name, top.reached, done, run.racers.length) : RACE_SAY.closest(top.name, run.steps, sci(top.last));
}
export const startText = (s: [number, number]) => `(${signed(String(s[0]))}, ${signed(String(s[1]))})`;
/**
 * What the race's sentence and its start say. The page writes these; the build writes the first and keeps
 * room for the longest of the rest (`sized` in parts.ts), so neither changes height as the race is used.
 */
export const RACE_SAY = {
  won: (name: string, steps: number, done: number, of: number) => `${name} first, in ${stepCount(steps)}. ${done} of ${of} under the line.`,
  closest: (name: string, steps: number, f: string) => `${name} got closest in ${stepCount(steps)}, to f = ${f}. A hard start: try one nearer a valley.`,
  racing: "Racing all fifteen in this tab…",
  playing: (start: [number, number]) => `All fifteen racing from ${startText(start)}…`,
  /** A start moved with the arrow keys, not yet raced from. */
  aimed: (start: [number, number]) => `${startText(start)}, press Enter to race`,
  /** The start with the most characters a click or the keys can give: two places, a minus, a whole number. */
  widest: [-4.75, -4.75] as [number, number],
};

/* ---------- Learn a filter ---------- */

export type KernelName = "edges" | "blur" | "sharpen" | "outline" | "emboss";
export const KERNELS: Record<KernelName, { label: string; long: string; k: number[] }> = {
  edges: { label: "Edges", long: "Sobel, vertical edges", k: [-1, 0, 1, -2, 0, 2, -1, 0, 1] },
  outline: { label: "Outline", long: "Laplacian outline", k: [-1, -1, -1, -1, 8, -1, -1, -1, -1] },
  sharpen: { label: "Sharpen", long: "sharpen", k: [0, -1, 0, -1, 5, -1, 0, -1, 0] },
  emboss: { label: "Emboss", long: "emboss", k: [-2, -1, 0, -1, 1, 1, 0, 1, 2] },
  blur: { label: "Blur", long: "Gaussian blur", k: [1, 2, 1, 2, 4, 2, 1, 2, 1].map((v) => v / 16) },
};
/** A kernel's long name as the caption under its picture, which starts a line ("Sharpen", not "sharpen"). */
export const kernelCaption = (k: KernelName) => KERNELS[k].long.charAt(0).toUpperCase() + KERNELS[k].long.slice(1);
export type FilterImage = "mascot" | "digits";
export const FILTER_IMAGES: [FilterImage, string][] = [
  ["digits", "Handwriting"],
  ["mascot", "The mascot"],
];
/** 64 × 64 grey levels, 0 to 255, row by row. */
export interface Picture {
  width: number;
  height: number;
  pixels: number[];
}
/** The steps whose learned image the page shows: close together early, where the picture changes fastest. */
export const FILTER = { steps: 500, lr: 0.1, seed: 7, frames: [0, 1, 2, 4, 6, 9, 13, 19, 27, 38, 54, 76, 108, 152, 215, 305, 500] } as const;

export const filterRequest = (picture: Picture, kernel: KernelName) => ({
  op: "filter",
  width: picture.width,
  height: picture.height,
  image: picture.pixels,
  kernel: KERNELS[kernel].k,
  steps: FILTER.steps,
  lr: FILTER.lr,
  seed: FILTER.seed,
  frames: FILTER.frames,
  optimizer: "adam",
});

export interface FilterRun {
  width: number;
  height: number;
  kernel: number[];
  /** The image through the target kernel, as bytes in base64: the range below maps to 0 to 255. */
  target: string;
  range: [number, number];
  losses: (number | string)[];
  /** The learned kernel after each step, 9 values a step, to five figures. */
  kernels: (number | string)[];
  /** Each step's largest gap between a learned weight and the kernel's, worked out from the exact weights, to five figures. */
  gaps: (number | string)[];
  frames: { step: number; image: string }[];
  learned: number[];
  fingerprint: string;
}

/** The picture and kernel the filter lab opens on, and what the build records for it. */
export const FILTER_FIRST: { image: FilterImage; kernel: KernelName } = { image: "digits", kernel: "edges" };
export interface FilterData {
  /** Both pictures, grey levels as bytes in base64. */
  pictures: Record<FilterImage, { width: number; height: number; pixels: string }>;
  run: FilterRun;
}
/** The filter lab's readouts at one step: the loss, and the largest gap between a learned weight and the kernel's. */
export function filterReadouts(run: Pick<FilterRun, "losses" | "kernels" | "gaps">, step: number) {
  const k = Math.max(0, Math.min(step, run.losses.length - 1));
  return { step: fmt(k), loss: sci(run.losses[k]!), gap: sci(run.gaps[k]!), learned: run.kernels.slice(9 * k, 9 * k + 9) };
}
/** The sentence under the filter lab once a run has played, with how long it took when it was trained in this tab. */
export function filterSummary(run: FilterRun, kernel: KernelName, ms?: number) {
  const end = filterReadouts(run, run.losses.length - 1);
  return FILTER_SAY.done(kernel, n(run.gaps.at(-1)!) < 1e-3, end, ms);
}
/**
 * What the filter lab's status line says. The page writes these; the build writes the first and keeps room
 * for the longest of the rest (`sized` in parts.ts), so the line holds its height through a run.
 */
export const FILTER_SAY = {
  training: "Training in this tab…",
  learning: "Learning the kernel from the two pictures…",
  done: (kernel: KernelName, found: boolean, end: { loss: string; gap: string; step: string }, ms?: number) =>
    (found
      ? `Found the ${KERNELS[kernel].long} kernel from the two pictures alone: every weight within ${end.gap} of the real one after ${end.step} steps.`
      : `Matched the ${KERNELS[kernel].long} kernel's output to a loss of ${end.loss} in ${end.step} steps, every weight within ${end.gap} of the real one.`) +
    (ms === undefined ? "" : ` Trained in this tab in ${Math.round(ms)} ms.`),
};
/** Whether a kernel's outputs straddle zero (its weights sum to 0), so the page draws them in two colours. */
export const signedKernel = (k: number[]) => Math.abs(k.reduce((a, b) => a + b, 0)) < 1e-9;

/**
 * The first 49 test digits as a 7 × 7 mosaic with a pixel of dark between them: 64 × 64 grey levels, each
 * count from 0 to 16 scaled to 0 to 255.
 */
export function mosaic(test: Digits): Picture {
  const pixels = new Array<number>(64 * 64).fill(0);
  for (let d = 0; d < 49; d++)
    for (let p = 0; p < 64; p++) {
      const x = 1 + (d % 7) * 9 + (p % 8), y = 1 + Math.floor(d / 7) * 9 + Math.floor(p / 8);
      pixels[y * 64 + x] = Math.round((test.x[d * 64 + p]! * 255) / 16);
    }
  return { width: 64, height: 64, pixels };
}

/** A 3 × 3 kernel as cells, coloured by sign and size: teal above zero, orange below. */
export function kernelCells(values: (number | string)[], scale = Math.max(1e-9, ...values.map((v) => Math.abs(n(v))))) {
  return values
    .map((v) => {
      const x = n(v);
      const a = Math.min(1, Math.abs(x) / scale);
      return `<span class="${x < 0 ? "neg" : "pos"}" style="--a:${a.toFixed(3)}">${kernelText(x)}</span>`;
    })
    .join("");
}
export const kernelText = (x: number) => {
  const r = Math.round(x * 100) / 100;
  return (r < 0 ? "−" : "") + Math.abs(r).toFixed(2);
};

/** The loss over the run on a log scale, as an SVG path in a 300 × 100 box, from 10¹ down to 10⁻²⁴. */
export const LOSS_DECADES = [1, -24] as const;
export function lossPath(losses: (number | string)[], upTo = losses.length - 1) {
  const steps = losses.length - 1 || 1;
  const [top, bottom] = LOSS_DECADES;
  const y = (v: number) => {
    const l = Math.log10(Math.max(v, 1e-30));
    return (4 + ((top - Math.min(top, Math.max(bottom, l))) / (top - bottom)) * 92).toFixed(1);
  };
  let d = "";
  for (let i = 0; i <= upTo && i < losses.length; i++) d += `${i ? "L" : "M"}${((i / steps) * 300).toFixed(1)} ${y(n(losses[i]!))}`;
  return d;
}

/* ---------- Every learning-rate schedule ---------- */

/** Every scheduler steps through `epochs` with SGD at `lr`; `period` sets each one's pace. */
export const SCHEDULES = { epochs: 120, period: 30, lr: 0.1, surface: "bowl", start: [-2.5, 1], steps_per_epoch: 4, min: 6, max: 60 } as const;
export const schedulesRequest = (period: number = SCHEDULES.period) => ({
  op: "schedules",
  epochs: SCHEDULES.epochs,
  period,
  lr: SCHEDULES.lr,
  surface: SCHEDULES.surface,
  start: SCHEDULES.start,
  steps_per_epoch: SCHEDULES.steps_per_epoch,
});
export interface Schedule {
  name: string;
  /** The Rust that makes it, with the values used; composites add `  // what's inside`. */
  call: string;
  /** The learning rate at each epoch, to five figures. */
  lrs: (number | string)[];
  first: number | string;
  last: number | string;
  peak: number | string;
  /** ReduceLROnPlateau only: the loss it watched, each epoch. */
  watched: (number | string)[];
}
export interface ScheduleRun {
  epochs: number;
  period: number;
  lr: number;
  schedules: Schedule[];
  fingerprint: string;
}

/** One schedule as SVG paths in a 120 × 40 box: the rate as a line and an area under it, scaled to the run's starting rate. */
export function schedulePaths(s: Schedule, lr: number) {
  const k = s.lrs.length - 1 || 1;
  const pts = s.lrs.map((v, i) => `${((i / k) * 120).toFixed(2)} ${(38 - Math.min(1, Math.max(0, n(v) / lr)) * 34).toFixed(2)}`);
  const line = `M${pts.join("L")}`;
  let watched = "";
  if (s.watched.length) {
    const logs = s.watched.map((v) => Math.log10(Math.max(n(v), 1e-12)));
    const hi = Math.max(...logs), lo = Math.min(...logs), span = hi - lo || 1;
    watched = `M${logs.map((l, i) => `${((i / k) * 120).toFixed(2)} ${(4 + ((hi - l) / span) * 34).toFixed(2)}`).join("L")}`;
  }
  return { line, area: `${line}L120 38L0 38Z`, watched };
}
export const scheduleCall = (s: Schedule) => {
  const [code, note] = s.call.split("  // ");
  return { code: code!, note: note ?? "" };
};
export const rateText = (v: number | string) => {
  const x = n(v);
  return x === 0 ? "0" : x >= 0.001 ? String(Number(x.toPrecision(3))) : x.toExponential(1);
};
/** Faint marks at every period, as one SVG path in the 120 × 40 box. */
export function scheduleTicks(period: number, epochs: number) {
  let d = "";
  for (let e = period; e < epochs; e += period) d += `M${((e / (epochs - 1)) * 120).toFixed(2)} 2V38`;
  return d;
}
export const scheduleRange = (s: Schedule) => `${rateText(s.first)} → ${rateText(s.last)}`;
export const schedulePeak = (s: Schedule) => `peak ${rateText(s.peak)}, ends at ${rateText(s.last)}`;
/** The schedule the figure opens on, whose call it shows. */
export const SCHEDULE_FIRST = "OneCycleLR";
/** What the schedules' status line says. The build writes the first and keeps room for the other (`sized` in parts.ts). */
export const SCHEDULES_SAY = {
  recorded: (epochs: number) => `Stepped through ${epochs} epochs when this site was built, by the same engine. Press a schedule to see its call.`,
  done: (epochs: number, ms: number) => `All 15 stepped through ${epochs} epochs in this tab, ${Math.round(ms)} ms.`,
};
/** A schedule's detail as the figure shows it: its peak and end, its call and the note on the call. */
export const scheduleDetail = (s: Schedule) => ({ peak: schedulePeak(s), ...scheduleCall(s) });
export type ScheduleDetail = ReturnType<typeof scheduleDetail>;
/** The fifteen small multiples. The build writes them and the page rewrites their paths and numbers for each period. */
export function scheduleCards(run: ScheduleRun, selected: string = SCHEDULE_FIRST) {
  const ticks = scheduleTicks(run.period, run.epochs);
  const attr = (v: string) => v.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return run.schedules
    .map((s) => {
      const p = schedulePaths(s, run.lr);
      const { code, note } = scheduleCall(s);
      return `<li><button type="button" class="sc" data-name="${s.name}" data-call="${attr(code)}" data-note="${attr(note)}" data-peak="${attr(schedulePeak(s))}" aria-pressed="${s.name === selected}"><span class="sc-name">${s.name}</span><svg viewBox="0 0 120 40" preserveAspectRatio="none" aria-hidden="true"><path class="tk" d="${ticks}"/><path class="ar" d="${p.area}"/><path class="ln" d="${p.line}"/>${s.watched.length ? `<path class="wt" d="${p.watched}"/>` : ""}</svg><span class="sc-range">${scheduleRange(s)}</span></button></li>`;
    })
    .join("");
}

/**
 * The Newton figure's readouts for a run, keyed by the element each fills. The build writes the recorded
 * run's into the page and the page writes every run's with this, so the figure opens exactly as the page
 * draws it. Values that aren't finite arrive from the engine as strings.
 */
export function newtonReadouts(run: NewtonRun) {
  const num = (v: number | string) => (typeof v === "number" ? v : Number(v));
  const last = run.newton.at(-1)!;
  const gl = run.gd.at(-1)!;
  const word = (k: number) => (k === 1 ? "step" : "steps");
  return {
    "n-steps": String(run.newton.length - 1),
    "n-word": word(run.newton.length - 1),
    "n-f": num(last.f) === 0 ? "0" : num(last.f).toExponential(1),
    "g-steps": fmt(run.gd_steps),
    "g-word": word(run.gd_steps),
    // A start on the minimum itself gives f = 0 on both sides, written alike.
    "g-f": num(gl[2]) === 0 ? "0" : num(gl[2]) < 1e-10 ? num(gl[2]).toExponential(1) : num(gl[2]).toPrecision(2),
    /** The Hessian at Newton's first step, as the cells of a 2 × 2 grid: whole numbers from 100 up, with a real minus sign. */
    hessian: run.newton[0]!.hessian
      .map(num)
      .map((v) => {
        const t = Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1);
        // A value that rounds to zero is written "0.0", never "−0.0".
        return `<span>${Number(t) === 0 ? t.replace("-", "") : signed(t)}</span>`;
      })
      .join(""),
  };
}
