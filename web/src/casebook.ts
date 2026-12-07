/**
 * Six parity bugs, with the inputs and PyTorch values recorded in the commits that fixed them.
 * The build runs the engine on these inputs and renders the table; the page runs it again live, and
 * the tests hold the engine to the PyTorch values. The shortcut column is evaluated once, by the build.
 */
import { rng } from "./datasets";

export type Num = number;
/** -0 and NaN are values here, so equality is Object.is. */
export const same = (a: Num, b: Num) => Object.is(a, b);

/**
 * One table cell's values, each marked against PyTorch's. A value the engine didn't return is shown as
 * a dash and counts as a mismatch, so a short answer can't pass for a right one.
 */
export function compare(values: Num[], torch: Num[]): { text: string; ok: boolean }[] {
  return Array.from({ length: Math.max(values.length, torch.length) }, (_, i) =>
    i < values.length && i < torch.length ? { text: show(values[i]!), ok: same(values[i]!, torch[i]!) } : { text: i < values.length ? show(values[i]!) : "—", ok: false },
  );
}

/** The cdist row: the largest distance from a point to itself, which must be exactly 0 for every row. */
export function cdistWorst(diag: Num[]): { text: string; ok: boolean } {
  if (diag.length !== CDIST.rows) return { text: "—", ok: false };
  const worst = Math.max(...diag.map(Math.abs));
  return { text: show(worst), ok: worst === 0 };
}

export function show(v: Num): string {
  if (Number.isNaN(v)) return "NaN";
  if (v === Infinity) return "∞";
  if (v === -Infinity) return "−∞";
  if (Object.is(v, -0)) return "−0.0";
  if (v === 0) return "0.0";
  const s = Math.abs(v) < 1e-4 ? v.toExponential() : String(v);
  return s.replaceAll("-", "−");
}

export const POW = { base: [-2, -2, -8, 2, 3], exp: [3, 2, 1, 3, 2], torch: [-8, 4, -8, 8, 9] };
export const REM = { a: [24.352941176470587, -7.5, -3.0], b: [0.5294117647058824, 2.5, 3.0], torch: [0.5294117647058808, -0, -0] };
export const POOL = { x: [1, 1, NaN, 4, 5, NaN, NaN, NaN, -0, 0], torch: [1, NaN, NaN, NaN, -0] };
export const ZERO = { x: [1, 2], torch: [-0, -0] };
export const CDIST = { rows: 8, cols: 16, before: 5.96e-8 };
export const DRAWS = 400;

/**
 * What the casebook's status line says. The page writes these; the build writes the first and keeps room for
 * the longest of the rest (`sized` in parts.ts), so the line holds its height through a run.
 */
export const CASEBOOK_SAY = {
  recorded: "Computed by the engine when this site was built. Run it again to recompute them in this tab, with new random draws.",
  running: "Running the six cases in this tab…",
  done: (ms: number, agree: number, checks: number, old: number) =>
    `Computed in this tab in ${ms.toFixed(1)} ms. The fixed engine agrees with PyTorch in ${agree} of ${checks} checks; the old addcdiv order matched ${old} of ${DRAWS} new draws.`,
  failed: (problem: string) => `${problem} Press the button to try again.`,
};

/* ---------- The shortcuts, as FrankenTorch used to compute them ---------- */
export const shortcut = {
  pow: () => POW.base.map((x, i) => Math.exp(POW.exp[i]! * Math.log(x))),
  rem: () => REM.a.map((a, i) => a - Math.floor(a / REM.b[i]!) * REM.b[i]!),
  pool: () => {
    const out: number[] = [];
    for (let i = 0; i + 2 <= POOL.x.length; i += 2) {
      let m = -Infinity;
      for (const v of POOL.x.slice(i, i + 2)) if (v > m) m = v;
      out.push(m);
    }
    return out;
  },
  // The accumulators started each slot from 0.0 + g, and 0.0 + (−0.0) is +0.0.
  zero: () => ZERO.x.map(() => 0 + -0),
};

/** Random addcdiv and cdist inputs; the seed changes on each live run. */
export function draws(seed: number) {
  const r = rng(seed);
  const wide = () => (r() * 2 - 1) * 10 ** (r() * 4 - 2);
  const input = Array.from({ length: DRAWS }, wide);
  const t1 = Array.from({ length: DRAWS }, wide);
  const t2 = Array.from({ length: DRAWS }, () => {
    const v = wide();
    return Math.abs(v) < 1e-3 ? 0.5 : v;
  });
  const value = 0.1 + r() * 2.9;
  const cd = Array.from({ length: CDIST.rows * CDIST.cols }, () => Math.fround((r() * 2 - 1) * 3));
  return { input, t1, t2, value, cd };
}
export type Draws = ReturnType<typeof draws>;

export const request = (d: Draws) => ({
  op: "parity",
  pow_base: POW.base,
  pow_exp: POW.exp,
  rem_a: REM.a,
  rem_b: REM.b,
  pool: POOL.x.map((v) => (Number.isNaN(v) ? "NaN" : Object.is(v, -0) ? "-0" : v)),
  acd_in: d.input,
  acd_t1: d.t1,
  acd_t2: d.t2,
  acd_value: d.value,
  cd_rows: CDIST.rows,
  cd_cols: CDIST.cols,
  cd_x: d.cd,
});

/** The engine's JSON writes NaN and ±∞ as strings; everything else is a number, −0 included. */
export const revive = (xs: (number | string)[]): number[] =>
  xs.map((v) => (v === "NaN" ? NaN : v === "Infinity" ? Infinity : v === "-Infinity" ? -Infinity : (v as number)));

export interface Engine {
  pow: number[];
  remainder: number[];
  maxpool: number[];
  zero_grad: number[];
  zero_grad_bits: string[];
  addcdiv: number[];
  cdist_diag: number[];
}

/** How the two addcdiv associations compare with the engine on one set of draws. */
export function addcdivTally(d: Draws, engine: number[]) {
  let oldMatches = 0;
  let engineMatches = 0;
  for (let i = 0; i < DRAWS; i++) {
    const torch = d.input[i]! + (d.value * d.t1[i]!) / d.t2[i]!;
    const old = d.input[i]! + d.value * (d.t1[i]! / d.t2[i]!);
    if (same(old, torch)) oldMatches++;
    if (same(engine[i]!, torch)) engineMatches++;
  }
  return { oldMatches, engineMatches };
}
