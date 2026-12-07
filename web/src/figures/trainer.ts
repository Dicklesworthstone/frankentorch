/**
 * The hero: a small network trained by the engine in a worker, drawn as it learns. It opens on the
 * run the build recorded with the same engine, so the field is never empty while the engine loads.
 */
import { config, call, warm } from "../client/engine";
import { DEFAULT, EXTENT, OPTIMIZERS, RATES, START_RATE, STEPS, percent, request, unpack, type Config, type Dataset, type OptimizerName, type Points, type Run } from "../datasets";
import { $, blocked, getJson, hold, problem, reduced, seen, segmented, setAttr, setText, slider } from "./lib";

const BG = [5, 8, 6];
const FLAME = [255, 138, 43];
const TEAL = [47, 211, 176];
const key = (c: Config) => `${c.dataset}/${c.optimizer}/${c.hidden}/${c.lr}`;
/** How long before a frame of the run is due the reveal starts watching every animation frame again: three at 60 Hz. */
const WAKE = 50;

export default function trainer(root: HTMLElement) {
  const canvas = $<HTMLCanvasElement>(root, "canvas");
  const ctx = canvas.getContext("2d")!;
  const out = (name: string) => $(root, `[data-out="${name}"]`);
  const curve = $<SVGPathElement>(root, ".curve-line");
  const area = root.querySelector<SVGPathElement>(".curve-area");
  const at = $<SVGLineElement>(root, ".curve-at");
  const again = $<HTMLButtonElement>(root, "[data-again]");
  const cfg: Config = { ...DEFAULT };
  // The points come from the build, not from this browser's Math.sin: see `request` in datasets.ts.
  // A failed download is not kept, so the next run asks again.
  let loading: Promise<Record<Dataset, Points>> | undefined;
  const sets = () =>
    (loading ??= getJson<Record<Dataset, Points>>(config.points).catch((error) => {
      loading = undefined;
      throw error;
    }));
  let data: Points = { xs: [], ys: [] };
  let run: Run | undefined;
  let frames: Uint8Array[] = [];
  let shown = 0;
  let anim = 0;
  let nap = 0;
  let pending = 0;
  const history: { key: string; fp: string; ms?: number; recorded?: boolean }[] = [];

  // One offscreen image per frame size; the field is drawn small and scaled up smoothly.
  const off = document.createElement("canvas");
  const offCtx = off.getContext("2d")!;

  function size() {
    const w = canvas.clientWidth || 480;
    const dpr = Math.min(2, devicePixelRatio || 1);
    const px = Math.round(w * dpr);
    if (canvas.width !== px) {
      canvas.width = px;
      canvas.height = px;
    }
  }

  function draw(frame?: Uint8Array) {
    size();
    const W = canvas.width;
    ctx.fillStyle = `rgb(${BG})`;
    ctx.fillRect(0, 0, W, W);
    if (frame && run) {
      const g = run.grid;
      if (off.width !== g) {
        off.width = g;
        off.height = g;
      }
      const img = offCtx.createImageData(g, g);
      for (let i = 0; i < g * g; i++) {
        const p = frame[i]! / 255;
        const c = p >= 0.5 ? FLAME : TEAL;
        const k = Math.min(1, Math.abs(p - 0.5) * 2) ** 0.8 * 0.5;
        img.data[i * 4] = BG[0]! + (c[0]! - BG[0]!) * k;
        img.data[i * 4 + 1] = BG[1]! + (c[1]! - BG[1]!) * k;
        img.data[i * 4 + 2] = BG[2]! + (c[2]! - BG[2]!) * k;
        img.data[i * 4 + 3] = 255;
      }
      offCtx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(off, 0, 0, W, W);
    }
    // The points: teal circles for one class, orange triangles for the other, so colour isn't the only cue.
    const s = W / (2 * EXTENT);
    const r = Math.max(2.6, W / 150);
    ctx.lineWidth = Math.max(1, W / 400);
    ctx.strokeStyle = "rgba(5,8,6,0.9)";
    for (let i = 0; i < data.ys.length; i++) {
      const x = (data.xs[2 * i]! + EXTENT) * s;
      const y = (EXTENT - data.xs[2 * i + 1]!) * s;
      ctx.beginPath();
      if (data.ys[i]) {
        ctx.moveTo(x, y - r * 1.25);
        ctx.lineTo(x + r * 1.1, y + r * 0.75);
        ctx.lineTo(x - r * 1.1, y + r * 0.75);
        ctx.closePath();
        ctx.fillStyle = "#ffb15e";
      } else {
        ctx.arc(x, y, r * 0.9, 0, Math.PI * 2);
        ctx.fillStyle = "#8eeed6";
      }
      ctx.fill();
      ctx.stroke();
    }
  }

  function lossCurve(r: Run) {
    const ls = r.losses.map(Number).filter(Number.isFinite);
    if (!ls.length) return;
    const lo = Math.log(Math.max(1e-4, Math.min(...ls)));
    const hi = Math.log(Math.max(...ls));
    const y = (v: number) => 4 + (1 - (Math.log(Math.max(1e-4, v)) - lo) / Math.max(1e-9, hi - lo)) * 40;
    const line = ls.map((v, i) => `${i ? "L" : "M"}${((i / (ls.length - 1)) * 300).toFixed(1)} ${y(v).toFixed(1)}`).join("");
    // A run played again redraws the same curve: SVG geometry set to the value it has still repaints.
    setAttr(curve, "d", line);
    if (area) setAttr(area, "d", `${line}L300 48L0 48Z`);
  }

  /** The flag on the fingerprint chip: where the weights on screen came from. */
  const flag = (text: string, tone: "" | "ok" | "bad" | "busy" = "") => {
    const el = out("flag");
    el.textContent = text;
    el.className = `flag ${tone}`;
  };
  const label = (c: Config) => `2→${c.hidden}→${c.hidden}→1 · ${OPTIMIZERS.find(([k]) => k === c.optimizer)?.[1] ?? c.optimizer}`;

  function show(i: number) {
    if (!run) return;
    shown = i;
    const snap = run.snaps[i]!;
    draw(frames[i]);
    const step = snap.step;
    setText(out("step"), String(step));
    const loss = Number(run.losses[Math.min(step, run.losses.length - 1)]);
    setText(out("loss"), Number.isFinite(loss) ? loss.toFixed(4) : "NaN");
    setText(out("acc"), percent(run.accuracy[step] ?? 0));
    const x = String((step / STEPS) * 300);
    setAttr(at, "x1", x);
    setAttr(at, "x2", x);
    root.toggleAttribute("data-done", i === run.snaps.length - 1);
    setText(out("fp"), i === run.snaps.length - 1 ? run.fingerprint : "…");
  }

  function play(r: Run) {
    run = r;
    frames = r.snaps.map((s) => unpack(s.p));
    lossCurve(r);
    cancelAnimationFrame(anim);
    clearTimeout(nap);
    if (reduced) return show(frames.length - 1);
    const start = performance.now();
    const duration = 2400;
    // The run's frames are due every duration / frames.length ms (114 ms for the 21 of a run), and the canvas
    // only changes when the next one is. In between the loop sleeps, waking WAKE ms before that time to look
    // every frame again, so each frame still appears on the first animation frame at or past its time.
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      const i = Math.min(frames.length - 1, Math.floor(t * frames.length));
      if (i !== shown || t === 1) show(i);
      if (t === 1) return;
      const wait = start + (duration * (shown + 1)) / frames.length - WAKE - performance.now();
      if (wait > 0) nap = window.setTimeout(() => (anim = requestAnimationFrame(tick)), wait);
      else anim = requestAnimationFrame(tick);
    };
    shown = -1;
    anim = requestAnimationFrame(tick);
  }

  function report() {
    const last = history.at(-1)!;
    const n = history.length;
    const twin = history.slice(0, -1).findLastIndex((h) => h.key === last.key);
    const ms = last.ms ? `${Math.round(last.ms)} ms in this tab. ` : "";
    if (twin >= 0) {
      const same = history[twin]!.fp === last.fp;
      out("runs").innerHTML = `<b>Run ${n}</b>: ${ms}${same ? `<span class="same">Fingerprint identical to run ${twin + 1}${history[twin]!.recorded ? ", which the build recorded" : ""}.</span>` : `<span class="diff">Fingerprint differs from run ${twin + 1}.</span>`}`;
      flag(same ? "Identical" : "Differs", same ? "ok" : "bad");
    } else {
      out("runs").innerHTML = `<b>Run ${n}</b>: ${ms}${n > 1 ? "New settings, new weights. " : ""}Press Train again to repeat this exact run.`;
      flag("New run");
    }
  }

  async function train() {
    const ticket = ++pending;
    // The settings as they are now: a later change starts its own run, and this one is dropped.
    const c = { ...cfg };
    root.setAttribute("data-busy", "");
    hold(again, true);
    out("net").textContent = label(c);
    flag("Training", "busy");
    out("runs").textContent = warm ? "Training in this tab…" : `Fetching the engine (${root.dataset.mb} MB, once), then training in this tab…`;
    try {
      const chosen = (await sets())[c.dataset];
      if (ticket !== pending) return;
      const { result, ms } = await call<Run>(request(c, chosen));
      if (ticket !== pending) return;
      data = chosen;
      history.push({ key: key(c), fp: result.fingerprint, ms });
      play(result);
      report();
    } catch (error) {
      if (ticket === pending) {
        out("runs").textContent = `${problem(error)} Press Train again to retry.`;
        flag("Not run", "bad");
      }
    } finally {
      if (ticket === pending) {
        root.removeAttribute("data-busy");
        hold(again, false);
      }
    }
  }

  // The new points appear with the new field, when the run comes back.
  const changed = () => void train();
  segmented(root, "dataset", (v) => {
    cfg.dataset = v as Dataset;
    changed();
  });
  const rate = slider(root, "lr", (i) => String(RATES[i]), (i) => {
    cfg.lr = RATES[i]!;
    changed();
  });
  segmented(root, "optimizer", (v) => {
    cfg.optimizer = v as OptimizerName;
    cfg.lr = START_RATE[cfg.optimizer];
    rate.value = String(RATES.indexOf(cfg.lr));
    rate.dispatchEvent(new Event("input"));
    changed();
  });
  slider(root, "hidden", String, (v) => {
    cfg.hidden = v;
    changed();
  });
  again.addEventListener("click", () => blocked(again) || void train());
  new ResizeObserver(() => run && show(Math.max(0, shown))).observe(canvas);

  draw();
  Promise.all([getJson<Run>(config.run), sets()]).then(
    ([recorded, all]) => {
      // A run trained here already holds the field; the recorded one would only cover it.
      if (run) return;
      data = all[DEFAULT.dataset];
      history.push({ key: key(DEFAULT), fp: recorded.fingerprint, recorded: true });
      run = recorded;
      // Until the run plays only its last frame shows, and playing unpacks every frame.
      const last = recorded.snaps.length - 1;
      frames = [];
      frames[last] = unpack(recorded.snaps[last]!.p);
      lossCurve(recorded);
      show(last);
      // With reduced motion playing would only draw this same last frame again.
      seen(root, () => run === recorded && !reduced && play(recorded));
    },
    (error) => {
      console.warn("The recorded run didn't load", error);
      if (!pending) out("runs").textContent = "The recorded run didn't load. Press Train again to train one here.";
    },
  );
}
