/**
 * Learn a filter by backprop. The engine runs a picture through a classic 3 × 3 kernel with conv2d, then
 * starts a kernel of its own from random numbers and trains it with conv2d, mse_loss, backward and Adam
 * until its output matches. This plays the run back: the learned image, the nine weights and the loss.
 */
import { call, config } from "../client/engine";
import { FILTER, FILTER_FIRST, KERNELS, filterReadouts, filterRequest, filterSummary, kernelCells, lossPath, signedKernel, type FilterData, type FilterImage, type FilterRun, type KernelName, type Picture } from "../labs";
import { $, $$, blocked, getJson, hold, problem, reduced, segmented, setAttr, setText } from "./lib";

const PLAY_MS = 6000;
const DARK = [11, 9, 24] as const;

/** Bytes in base64 as an array. */
function bytes(b64: string) {
  const s = atob(b64);
  const a = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i);
  return a;
}

/** A colour for each byte, as one 32-bit pixel: grey levels, or orange below zero and teal above for a kernel whose outputs straddle it. */
function palette(range: [number, number] | null): Uint32Array {
  const bytes = new Uint8ClampedArray(256 * 4);
  const mix = (to: readonly number[], t: number, i: number) => {
    for (let c = 0; c < 3; c++) bytes[4 * i + c] = DARK[c]! + (to[c]! - DARK[c]!) * t;
    bytes[4 * i + 3] = 255;
  };
  for (let i = 0; i < 256; i++) {
    if (!range) {
      mix([244, 240, 255], i / 255, i);
      continue;
    }
    const [lo, hi] = range;
    const v = lo + (i / 255) * (hi - lo);
    const t = v / Math.max(Math.abs(lo), Math.abs(hi), 1e-12);
    mix(t >= 0 ? [120, 240, 210] : [255, 150, 60], Math.abs(t) ** 0.7, i);
  }
  // ImageData is RGBA in memory order, so a 32-bit view of these bytes is a pixel per entry on any machine.
  return new Uint32Array(bytes.buffer);
}

export default function filter(root: HTMLElement) {
  const out = (name: string) => $(root, `[data-out="${name}"]`);
  const pic = (name: string) => $<HTMLCanvasElement>(root, `canvas[data-pic="${name}"]`);
  const again = $<HTMLButtonElement>(root, '[data-act="again"]');
  const clip = $(root, ".fl-loss clipPath rect");
  const curve = $(root, ".fl-loss path.ln");
  const status = out("status");
  let data: FilterData | undefined;
  let image: FilterImage = FILTER_FIRST.image;
  let kernel: KernelName = FILTER_FIRST.kernel;
  let seed: number = FILTER.seed;
  const runs = new Map<string, FilterRun>();
  /** How long the engine took for each run made in this tab. */
  const took = new WeakMap<FilterRun, number>();
  let run: FilterRun | undefined;
  const grey = palette(null);
  let lut = grey;
  let frameShown = -1;
  let stepShown = -1;
  /** The run whose pictures, target kernel and loss curve are on the page; at first, the one the build wrote. */
  let statics: FilterRun | undefined;

  function paint(canvas: HTMLCanvasElement, values: Uint8Array, colours: Uint32Array) {
    const ctx = canvas.getContext("2d")!;
    const img = ctx.createImageData(canvas.width, canvas.height);
    const px = new Uint32Array(img.data.buffer);
    for (let i = 0; i < values.length; i++) px[i] = colours[values[i]!]!;
    ctx.putImageData(img, 0, 0);
  }
  const picture = (which: FilterImage): Picture => {
    const p = data!.pictures[which];
    return { width: p.width, height: p.height, pixels: [...bytes(p.pixels)] };
  };

  /** The figure at one step of the current run. */
  function at(step: number, final: boolean) {
    const r = run!;
    if (step !== stepShown) {
      stepShown = step;
      const now = filterReadouts(r, step);
      setText(out("step"), now.step);
      setText(out("loss"), now.loss);
      setText(out("gap"), now.gap);
      const cells = $$(out("learned"), "span");
      const scale = Math.max(...r.kernel.map(Math.abs));
      now.learned.forEach((v, i) => {
        const x = Number(v), cell = cells[i]!;
        const a = Math.min(1, Math.abs(x) / scale).toFixed(3);
        const text = (Math.round(x * 100) / 100 < 0 ? "−" : "") + Math.abs(Math.round(x * 100) / 100).toFixed(2);
        if (cell.textContent !== text) cell.textContent = text;
        const sign = x < 0 ? "neg" : "pos";
        if (cell.className !== sign) cell.className = sign;
        cell.style.setProperty("--a", a);
      });
      // Written as the build writes it ("300", not "300.0"), so opening on the run's end changes nothing.
      setAttr(clip, "width", String(Number(((step / (r.losses.length - 1)) * 300).toFixed(1))));
    }
    // The latest picture the run kept at or before this step.
    let f = 0;
    while (f + 1 < r.frames.length && r.frames[f + 1]!.step <= step) f++;
    if (f !== frameShown) {
      frameShown = f;
      paint(pic("learned"), bytes(r.frames[f]!.image), lut);
    }
    if (final) {
      const ms = took.get(r);
      setText(status, filterSummary(r, kernel) + (ms === undefined ? "" : ` Trained in this tab in ${Math.round(ms)} ms.`));
    }
  }

  /** Shows a run: the pictures and the target kernel, then the learning from its first step (or its end, with reduced motion). */
  function show(r: FilterRun, play: boolean) {
    cancelAnimationFrame(anim);
    run = r;
    if (statics !== r) {
      lut = palette(signedKernel(r.kernel) ? r.range : null);
      paint(pic("input"), bytes(data!.pictures[image].pixels), grey);
      paint(pic("target"), bytes(r.target), lut);
      // The build wrote the first run's kernel, name and curve into the page already.
      if (r !== data!.run || statics) {
        out("target-k").innerHTML = kernelCells(r.kernel);
        out("long").textContent = KERNELS[kernel].long;
        curve.setAttribute("d", lossPath(r.losses));
      }
      statics = r;
      frameShown = -1;
    }
    root.dataset.fp = r.fingerprint;
    stepShown = -1;
    if (!play || reduced) {
      playing = false;
      root.removeAttribute("data-playing");
      at(r.losses.length - 1, true);
      return;
    }
    playing = true;
    root.setAttribute("data-playing", "");
    elapsed = 0;
    at(0, false);
    status.textContent = "Learning the kernel from the two pictures…";
    resume();
  }

  /* ---------- Playing, only on screen ---------- */
  let anim = 0;
  let playing = false;
  let elapsed = 0;
  let since = 0;
  let onScreen = false;
  function frame(now: number) {
    const t = Math.min(1, (elapsed + now - since) / PLAY_MS);
    const last = run!.losses.length - 1;
    at(Math.round(last * t * t), t >= 1);
    if (t < 1) anim = requestAnimationFrame(frame);
    else {
      playing = false;
      root.removeAttribute("data-playing");
    }
  }
  function resume() {
    if (!playing || !onScreen) return;
    cancelAnimationFrame(anim);
    since = performance.now();
    anim = requestAnimationFrame((now) => {
      since = now;
      frame(now);
    });
  }
  function pause() {
    if (!playing) return;
    cancelAnimationFrame(anim);
    elapsed += performance.now() - since;
  }
  new IntersectionObserver((entries) => {
    onScreen = entries.at(-1)!.isIntersecting;
    if (onScreen) resume();
    else pause();
  }).observe(pic("learned"));

  /* ---------- Asking the engine ---------- */
  let ticket = 0;
  async function learn() {
    // Before the pictures arrive a choice waits for them; the download's handler asks again.
    if (!data) return;
    const key = `${image}/${kernel}/${seed}`;
    const known = runs.get(key);
    // A choice supersedes any run still training, even when its own is already made: that run's answer
    // would otherwise land on this choice, its pictures under this kernel's name.
    const mine = ++ticket;
    if (known) {
      root.removeAttribute("data-busy");
      hold(again, false);
      return show(known, true);
    }
    root.setAttribute("data-busy", "");
    hold(again, true);
    status.textContent = "Training in this tab…";
    try {
      const { result, ms } = await call<FilterRun>({ ...filterRequest(picture(image), kernel), seed });
      // Kept even when a later choice has taken over: picking this one again then shows it without training.
      runs.set(key, result);
      took.set(result, ms);
      if (mine !== ticket) return;
      show(result, true);
    } catch (error) {
      if (mine === ticket) status.textContent = problem(error);
    } finally {
      if (mine === ticket) {
        root.removeAttribute("data-busy");
        hold(again, false);
      }
    }
  }
  segmented(root, "image", (v) => {
    image = v as FilterImage;
    void learn();
  });
  segmented(root, "kernel", (v) => {
    kernel = v as KernelName;
    void learn();
  });
  again.addEventListener("click", () => {
    if (blocked(again) || !data) return;
    seed += 1;
    void learn();
  });

  getJson<FilterData>(config.filter).then(
    (d) => {
      data = d;
      runs.set(`${FILTER_FIRST.image}/${FILTER_FIRST.kernel}/${FILTER.seed}`, d.run);
      if (image !== FILTER_FIRST.image || kernel !== FILTER_FIRST.kernel) return void learn();
      // The page already shows this run at its end; the pictures join it, and the learning plays once it is in view.
      show(d.run, false);
      let first = true;
      new IntersectionObserver(
        (entries, watch) => {
          if (!entries.at(-1)!.isIntersecting || !first) return;
          first = false;
          watch.disconnect();
          if (run === d.run && !reduced) show(d.run, true);
        },
        { threshold: 0.35 },
      ).observe(pic("learned"));
    },
    (error) => {
      status.textContent = problem(error);
    },
  );
}
