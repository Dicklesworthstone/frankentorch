/**
 * `bun run test`: the claims the page makes about the engine, checked against the engine itself.
 * Needs engine/dist/ft-web.wasm (`bun run engine`).
 */
import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { CDIST, DRAWS, POOL, POW, REM, ZERO, addcdivTally, cdistWorst, compare, draws, request as parityRequest, revive, same, shortcut } from "./casebook";
import { DATASETS, DEFAULT, STEPS, pack, percent, points, request as trainRequest, unpack } from "./datasets";
import { load as loadDigits } from "./digits";
import { apiMethods } from "./facts";
import {
  FILTER,
  GD_STEPS,
  KERNELS,
  RACE,
  RACERS,
  RACE_FIRST,
  digitsRequest,
  filterRequest,
  mosaic,
  newtonRequest,
  raceRequest,
  schedulesRequest,
  type DigitsRun,
  type FilterRun,
  type KernelName,
  type RaceRun,
  type ScheduleRun,
} from "./labs";
import { families, squarify } from "./treemap";
import { runWasi } from "./wasi";

const module = new WebAssembly.Module(readFileSync(join(import.meta.dir, "../engine/dist/ft-web.wasm")));
const engine = async (req: object) => JSON.parse(await runWasi(module, JSON.stringify(req)));
const bits = (xs: number[]) => xs.map((x) => (Object.is(x, -0) ? "-0" : String(x)));

describe("training", () => {
  test("the same points and settings give the same fingerprint every time", async () => {
    const req = trainRequest(DEFAULT, points(DEFAULT.dataset));
    const [a, b] = [await engine(req), await engine(req)];
    expect(a.fingerprint).toMatch(/^[0-9a-f]{16}$/);
    expect(b.fingerprint).toBe(a.fingerprint);
    expect(b.losses).toEqual(a.losses);
  });

  test("the opening run learns the spiral", async () => {
    const run = pack(await engine(trainRequest(DEFAULT, points(DEFAULT.dataset))));
    expect(run.accuracy.at(-1)!).toBeGreaterThanOrEqual(0.95);
    expect(Number(run.losses.at(-1))).toBeLessThan(Number(run.losses[0]) / 5);
  });

  test("loss and accuracy are reported for the same models, the last one included", async () => {
    const run = await engine(trainRequest(DEFAULT, points(DEFAULT.dataset)));
    expect(run.losses.length).toBe(STEPS + 1);
    expect(run.accuracy.length).toBe(STEPS + 1);
    expect(run.snaps.at(-1).step).toBe(STEPS);
  });

  test("a malformed request is refused, not reinterpreted", async () => {
    const good = trainRequest(DEFAULT, points(DEFAULT.dataset));
    expect((await engine({ ...good, xs: [0, "x", ...good.xs.slice(2)] })).error).toMatch(/xs: "x" is not a number/);
    expect((await engine({ ...good, steps: -5 })).error).toMatch(/steps: -5 is not a whole number/);
    expect((await engine({ ...good, lr: "fast" })).error).toMatch(/lr: "fast" is not a number/);
    expect((await engine({ ...parityRequest(draws(1)), acd_t2: [1] })).error).toMatch(/same length/);
    expect((await engine({ ...good, optimizer: "adamm" })).error).toMatch(/optimizer: "adamm" is not one of/);
    expect((await engine({ op: "tape", mode: "lenient" })).error).toMatch(/mode: "lenient"/);
    expect((await engine({ op: "nope" })).error).toMatch(/unknown op/);
  });

  test("snapshots survive packing", async () => {
    const raw = await engine(trainRequest(DEFAULT, points("xor")));
    const run = pack(structuredClone(raw));
    // Every snapshot comes back byte for byte, not only at the right length.
    expect(raw.snaps.length).toBeGreaterThan(0);
    expect(run.snaps.length).toBe(raw.snaps.length);
    run.snaps.forEach((s, i) => expect([...unpack(s.p)]).toEqual(raw.snaps[i].p));
  });

  test("every dataset is 200 points with both classes well represented", () => {
    for (const [d] of DATASETS) {
      const p = points(d);
      const ones = p.ys.filter((y) => y === 1).length;
      expect(p.ys.length).toBe(200);
      expect(p.xs.length).toBe(400);
      if (d === "xor") expect(Math.abs(ones - 100)).toBeLessThan(20);
      else expect(ones).toBe(100);
    }
  });
});

describe("the casebook", () => {
  test("the engine returns PyTorch's recorded values, bit for bit", async () => {
    const r = await engine(parityRequest(draws(1)));
    expect(bits(revive(r.pow))).toEqual(bits(POW.torch));
    expect(bits(revive(r.remainder))).toEqual(bits(REM.torch));
    expect(bits(revive(r.maxpool))).toEqual(bits(POOL.torch));
    expect(bits(revive(r.zero_grad))).toEqual(bits(ZERO.torch));
    expect(Math.max(...revive(r.cdist_diag).map(Math.abs))).toBe(0);
    expect(revive(r.cdist_diag).length).toBe(CDIST.rows);
  });

  test("the old shortcuts give the wrong answers the commits describe", () => {
    expect(shortcut.pow().slice(0, 3).every(Number.isNaN)).toBe(true);
    expect(shortcut.pow().slice(3).every((v, i) => v !== POW.torch[i + 3])).toBe(true);
    expect(bits(shortcut.rem())).not.toEqual(bits(REM.torch));
    expect(bits(shortcut.pool())).toEqual(bits([1, 4, 5, -Infinity, -0]));
  });

  test("addcdiv matches PyTorch's association on every draw", async () => {
    for (const seed of [1, 2, 3]) {
      const d = draws(seed);
      const r = await engine(parityRequest(d));
      const tally = addcdivTally(d, revive(r.addcdiv));
      expect(tally.engineMatches).toBe(DRAWS);
      expect(tally.oldMatches).toBeLessThan(DRAWS);
    }
  });

  test("equality treats −0 and NaN as values", () => {
    expect(same(-0, 0)).toBe(false);
    expect(same(NaN, NaN)).toBe(true);
  });

  test("a value the engine didn't return counts as a mismatch", () => {
    expect(compare([1, 2], [1, 2, 3]).map((c) => c.ok)).toEqual([true, true, false]);
    expect(compare([1, 2], [1, 2, 3])[2]!.text).toBe("—");
    expect(cdistWorst([0, 0]).ok).toBe(false);
    expect(cdistWorst(Array(CDIST.rows).fill(0)).ok).toBe(true);
  });

  test("accuracy keeps its half percent", () => {
    expect(percent(0.995)).toBe("99.5%");
    expect(percent(1)).toBe("100%");
    expect(percent(0.92)).toBe("92%");
  });
});

describe("the lab", () => {
  const handwriting = loadDigits();
  let run: DigitsRun;
  test("training on real handwriting is deterministic and reads unseen writers well", async () => {
    const req = digitsRequest(handwriting.train, handwriting.test);
    const [a, b] = [await engine(req), await engine(req)];
    expect(a.error).toBeUndefined();
    expect(b.fingerprint).toBe(a.fingerprint);
    expect(a.curve.at(-1).test).toBeGreaterThan(0.93);
    expect(a.confusion.flat().reduce((n: number, v: number) => n + v, 0)).toBe(handwriting.test.y.length);
    run = a;
  }, 30_000);

  test("the safetensors file has PyTorch's keys and shapes and the exact weights", () => {
    const bytes = Buffer.from(run.safetensors, "base64");
    const headerLen = Number(bytes.readBigUInt64LE(0));
    const header = JSON.parse(bytes.subarray(8, 8 + headerLen).toString("utf8"));
    expect(header.__metadata__.format).toBe("pt");
    const data = bytes.subarray(8 + headerLen);
    for (const w of run.weights) {
      const entry = header[w.name];
      expect(entry.dtype).toBe("F64");
      expect(entry.shape).toEqual(w.shape);
      const [from, to] = entry.data_offsets;
      const values = new Float64Array(data.buffer.slice(data.byteOffset + from, data.byteOffset + to));
      expect([...values]).toEqual(w.values.map(Number));
    }
    expect(Object.keys(header).filter((k) => k !== "__metadata__").sort()).toEqual(["0.bias", "0.weight", "2.bias", "2.weight"]);
  });

  test("the ONNX file is a protobuf model with both linear layers and the Relu", () => {
    const bytes = Buffer.from(run.onnx, "base64");
    expect(bytes[0]).toBe(0x08); // field 1, ir_version, a varint
    const text = bytes.toString("latin1");
    for (const name of ["MatMul", "Add", "Relu", "pixels", "logits", "fc1.weight", "fc2.bias"]) expect(text.includes(name)).toBe(true);
  });

  test("a prediction agrees with the run and its gradient covers every pixel", async () => {
    const p = await engine({ op: "digits_predict", weights: run.weights, image: handwriting.test.x.slice(0, 64) });
    expect(p.top).toBe(run.predicted[0]);
    expect(p.probs.map(Number).reduce((a: number, b: number) => a + b, 0)).toBeCloseTo(1, 9);
    expect(p.saliency.length).toBe(64);
  });

  test("Newton with exact Hessians reaches the minimum while gradient descent is still on its way", async () => {
    const r = await engine(newtonRequest("rosenbrock"));
    const end = r.newton.at(-1);
    expect(r.newton.length).toBeLessThan(10);
    expect(Math.hypot(end.at[0] - 1, end.at[1] - 1)).toBeLessThan(1e-4);
    expect(r.gd_steps).toBe(GD_STEPS);
    expect(Number(r.gd.at(-1)[2])).toBeGreaterThan(1e-3);
    // On the bowl, a quadratic, one Newton step lands exactly on the minimum.
    const bowl = await engine(newtonRequest("bowl"));
    expect(bowl.newton.length).toBe(2);
    expect(bowl.newton[1].at).toEqual([0, 0]);
  });

  test("all fifteen optimizers race, and the board's claims hold for the opening race", async () => {
    const run = (await engine(raceRequest(RACE_FIRST))) as RaceRun;
    expect(run.racers.map((r) => r.name).sort()).toEqual(RACERS.map((r) => r.name).sort());
    for (const r of run.racers) {
      expect(r.stopped).toBeNull();
      // The start, and where each step lands.
      expect(r.path.length).toBe(3 * (RACE.steps + 1));
      // A racer counted as finished really was under the line at that step.
      if (r.reached !== null) expect(Number(r.path[3 * r.reached + 2])).toBeLessThan(RACE.target);
    }
    expect(run.field.length).toBe(RACE.grid * RACE.grid);
    expect(run.racers.filter((r) => r.reached !== null).length).toBeGreaterThanOrEqual(12);
    const again = (await engine(raceRequest(RACE_FIRST))) as RaceRun;
    expect(again.fingerprint).toBe(run.fingerprint);
  });

  test("the filter lab learns every kernel back from the handwriting", async () => {
    const picture = mosaic(loadDigits().test);
    for (const k of Object.keys(KERNELS) as KernelName[]) {
      const run = (await engine(filterRequest(picture, k))) as FilterRun;
      const gap = Math.max(...run.learned.map((v, i) => Math.abs(v - KERNELS[k].k[i]!)));
      expect(gap).toBeLessThan(1e-8);
      // The readout's gap is the same number, from the engine, to its five figures.
      expect(Math.abs(Number(run.gaps.at(-1)) - gap)).toBeLessThanOrEqual(gap * 1e-4);
      expect(run.frames.map((f) => f.step)).toEqual([...FILTER.frames]);
    }
  });

  test("every scheduler steps through the run, and the period reaches each call", async () => {
    const run = (await engine(schedulesRequest(12))) as ScheduleRun;
    expect(run.schedules.length).toBe(15);
    for (const s of run.schedules) expect(s.lrs.length).toBe(run.epochs);
    const step = run.schedules.find((s) => s.name === "StepLR")!;
    expect(step.call).toBe("StepLR::new(&opt, 12).gamma(0.5)");
    // StepLR halves the rate every 12 epochs.
    expect(Number(step.lrs[11])).toBeCloseTo(0.1, 12);
    expect(Number(step.lrs[12])).toBeCloseTo(0.05, 12);
    // ReduceLROnPlateau cuts the rate only once the loss it watches stops falling.
    const plateau = run.schedules.find((s) => s.name === "ReduceLROnPlateau")!;
    expect(plateau.watched.length).toBe(run.epochs);
    expect(Number(plateau.lrs.at(-1))).toBeLessThan(Number(plateau.lrs[0]));
  });
});

describe("the method map", () => {
  test("every session method lands in exactly one family, and the tiles fill the box", () => {
    const fams = families(apiMethods);
    expect(fams.reduce((n, f) => n + f.n, 0)).toBe(apiMethods.length);
    const tiles = squarify(fams.map((f) => f.n), 100, 42);
    expect(tiles.length).toBe(fams.length);
    expect(tiles.reduce((a, t) => a + t.w * t.h, 0)).toBeCloseTo(4200, 6);
    for (const t of tiles) {
      expect(t.x).toBeGreaterThanOrEqual(-1e-9);
      expect(t.y).toBeGreaterThanOrEqual(-1e-9);
      expect(t.x + t.w).toBeLessThanOrEqual(100 + 1e-9);
      expect(t.y + t.h).toBeLessThanOrEqual(42 + 1e-9);
    }
    // A tile is sized by its share: area over the whole box equals count over all methods.
    for (const t of tiles) expect((t.w * t.h) / 4200).toBeCloseTo(fams[t.i]!.n / apiMethods.length, 9);
  });
});

describe("the tape", () => {
  test("strict and hardened backward passes agree", async () => {
    const [strict, hardened] = [await engine({ op: "tape", mode: "strict" }), await engine({ op: "tape", mode: "hardened" })];
    // Each pass ran in the mode it was asked for; two passes in one mode would agree for the wrong reason.
    const ranIn = (run: { evidence: { summary: string }[] }, mode: string) => run.evidence.some((e) => e.summary.includes(`mode initialized to ${mode}`));
    expect(ranIn(strict, "Strict")).toBe(true);
    expect(ranIn(hardened, "Hardened")).toBe(true);
    expect(strict.fingerprint).toBe(hardened.fingerprint);
    expect(strict.order).toEqual(hardened.order);
    expect(strict.queue.pushes).toBe(strict.queue.pops);
  });
});
