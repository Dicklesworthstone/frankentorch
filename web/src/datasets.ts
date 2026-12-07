/**
 * The four toy datasets the hero trains on, and the settings of its training run. The build draws
 * the points once and ships them to the page (see `request`), so the run recorded at build time and
 * a run in the browser see the same points.
 */
export type Dataset = "spiral" | "moons" | "rings" | "xor";
export const DATASETS: [Dataset, string][] = [
  ["spiral", "Spiral"],
  ["moons", "Moons"],
  ["rings", "Rings"],
  ["xor", "XOR"],
];
export type OptimizerName = "adam" | "adamw" | "sgd" | "rmsprop";
export const OPTIMIZERS: [OptimizerName, string][] = [
  ["adam", "Adam"],
  ["adamw", "AdamW"],
  ["sgd", "SGD"],
  ["rmsprop", "RMSprop"],
];
/** Learning rates the slider steps through; each optimizer starts at the one that suits it. */
export const RATES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3];
export const START_RATE: Record<OptimizerName, number> = { adam: 0.03, adamw: 0.03, sgd: 0.1, rmsprop: 0.01 };
export const EXTENT = 1.6;
export const STEPS = 300;
export const EVERY = 15;
export const GRID = 48;

export interface Config {
  dataset: Dataset;
  optimizer: OptimizerName;
  hidden: number;
  lr: number;
}
export const DEFAULT: Config = { dataset: "spiral", optimizer: "adam", hidden: 16, lr: 0.03 };

/**
 * What the hero's status line says. The page writes these; the build writes the first and keeps room under
 * it for the longest of the rest (`sized` in parts.ts), so the line holds its height through a run.
 */
export const RUNS = {
  recorded: "Recorded when this site was built, by the same engine. Train again and the fingerprint comes back identical.",
  training: "Training in this tab…",
  fetching: (mb: string) => `Fetching the engine (${mb} MB, once), then training in this tab…`,
  /** A finished run: `twin` is the earlier run with the same settings, if there is one. */
  done: (n: number, ms: number | undefined, twin?: { run: number; same: boolean; recorded?: boolean }) => {
    const took = ms ? `${Math.round(ms)} ms in this tab. ` : "";
    if (!twin) return `<b>Run ${n}</b>: ${took}${n > 1 ? "New settings, new weights. " : ""}Press Train again to repeat this exact run.`;
    return `<b>Run ${n}</b>: ${took}${
      twin.same
        ? `<span class="same">Fingerprint identical to run ${twin.run}${twin.recorded ? ", which the build recorded" : ""}.</span>`
        : `<span class="diff">Fingerprint differs from run ${twin.run}.</span>`
    }`;
  },
  failed: (problem: string) => `${problem} Press Train again to retry.`,
  unloaded: "The recorded run didn't load. Press Train again to train one here.",
};

/** Accuracy over 200 points moves in steps of 0.5%, so it keeps a decimal where it has one: 199 right is 99.5%, not 100%. */
export const percent = (accuracy: number) => `${Math.round(accuracy * 1000) / 10}%`;

/** mulberry32: small, fast, and the same on every engine. */
export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * 2n points as flat [x0, y0, x1, y1, …] with labels 0 and 1: n per class, except XOR, where the
 * label is the sign of x·y and the classes come out close to even rather than exactly.
 */
export function points(kind: Dataset, n = 100): { xs: number[]; ys: number[] } {
  const r = rng({ spiral: 11, moons: 23, rings: 37, xor: 41 }[kind]);
  const noise = () => (r() + r() + r() - 1.5) * 0.12;
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < 2 * n; i++) {
    const c = i % 2;
    const t = Math.floor(i / 2) / n;
    let x = 0;
    let y = 0;
    if (kind === "spiral") {
      const radius = 0.12 + t * 1.25;
      const angle = t * 3.6 * Math.PI + c * Math.PI;
      x = radius * Math.cos(angle) + noise() * 0.6;
      y = radius * Math.sin(angle) + noise() * 0.6;
    } else if (kind === "moons") {
      const a = t * Math.PI;
      x = c ? 1 - Math.cos(a) - 0.5 : Math.cos(a) - 0.5;
      y = c ? 0.45 - Math.sin(a) + 0.2 : Math.sin(a) - 0.25;
      x = x * 0.95 + noise();
      y = y * 0.95 + noise();
    } else if (kind === "rings") {
      const a = r() * 2 * Math.PI;
      const radius = c ? 1.05 + noise() : 0.45 + noise();
      x = radius * Math.cos(a);
      y = radius * Math.sin(a);
    } else {
      x = (r() * 2 - 1) * 1.35;
      y = (r() * 2 - 1) * 1.35;
      if (Math.abs(x) < 0.08) x += Math.sign(x || 1) * 0.12;
      if (Math.abs(y) < 0.08) y += Math.sign(y || 1) * 0.12;
      xs.push(x, y);
      ys.push(x * y > 0 ? 1 : 0);
      continue;
    }
    xs.push(x, y);
    ys.push(c);
  }
  return { xs, ys };
}

export type Points = { xs: number[]; ys: number[] };

/**
 * The request the engine's `train` op takes. The points are passed in, not generated here: they come
 * from the build, because `Math.sin` and `Math.cos` may round differently from one JavaScript engine to
 * the next, and a last-bit difference in one input point is a different training run.
 */
export const request = (c: Config, data: Points) => ({
  op: "train",
  ...data,
  hidden: c.hidden,
  lr: c.lr,
  optimizer: c.optimizer,
  steps: STEPS,
  every: EVERY,
  grid: GRID,
  extent: EXTENT,
  seed: 7,
});

export interface Run {
  losses: (number | string)[];
  accuracy: number[];
  /** Probability of class 1 over the grid, one byte a cell, base64. */
  snaps: { step: number; p: string }[];
  grid: number;
  parameters: number;
  fingerprint: string;
}

/** Shades as base64, a third the size of a JSON array of bytes. */
export function pack(raw: { losses: (number | string)[]; accuracy: number[]; snaps: { step: number; p: number[] }[]; grid: number; parameters: number; fingerprint: string }): Run {
  const b64 = (bytes: number[]) => {
    let s = "";
    for (const b of bytes) s += String.fromCharCode(b);
    return btoa(s);
  };
  return { ...raw, snaps: raw.snaps.map((s) => ({ step: s.step, p: b64(s.p) })) };
}
export function unpack(p: string): Uint8Array {
  const s = atob(p);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}
