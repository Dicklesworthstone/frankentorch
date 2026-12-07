/**
 * Every optimizer in ft-optim, racing from one start on one surface. The engine runs each one's own `step`
 * on real autograd gradients and computes the surface; this plays the paths back and keeps the board. A tap
 * on the surface (or the arrow keys and Enter) races them again from there.
 *
 * Two canvases: the contour map, made once per surface and size in idle slices, and the paths above it,
 * redrawn each frame while the race plays, only while the figure is on screen.
 */
import { call, config } from "../client/engine";
import { RACE, RACE_FIRST, RACE_SAY, RACE_SURFACES, fmt, progress, raceResult, raceRows, raceRequest, raceSummary, racerOf, standings, startText, type RaceRun, type RaceSurface, type Racer } from "../labs";
import { contours } from "./contours";
import { $, $$, getJson, problem, reduced, segmented, setAttr, setText, slot } from "./lib";

const num = (v: number | string) => (typeof v === "number" ? v : Number(v));
/** How long a race takes to play: early steps go by slowly, where the fast ones finish. */
const PLAY_MS = 7000;
const SLICE = 4;

/** A racer, ready to draw: its points in surface units, and its best f so far at each step. */
interface Lane {
  r: Racer;
  colour: string;
  a: Float64Array;
  b: Float64Array;
  best: Float64Array;
  f0: number;
}
const lanes = (run: RaceRun): Lane[] =>
  standings(run).map((r) => {
    const k = r.path.length / 3;
    const a = new Float64Array(k), b = new Float64Array(k), best = new Float64Array(k);
    let low = Infinity;
    for (let i = 0; i < k; i++) {
      a[i] = num(r.path[3 * i]!);
      b[i] = num(r.path[3 * i + 1]!);
      const f = num(r.path[3 * i + 2]!);
      best[i] = low = Math.min(low, Number.isFinite(f) ? f : Infinity);
    }
    return { r, colour: racerOf(r.name).colour, a, b, best, f0: num(r.path[2]!) };
  });
/**
 * Each run's lanes, worked out once: a run shown again (the recorded one starting to play as it comes into
 * view, a surface picked again) takes them from here. Nothing changes a lane once it is made.
 */
const made = new WeakMap<RaceRun, Lane[]>();
const lanesOf = (run: RaceRun) => {
  let l = made.get(run);
  if (!l) made.set(run, (l = lanes(run)));
  return l;
};

export default function race(root: HTMLElement) {
  const bg = $<HTMLCanvasElement>(root, "canvas.rc-bg");
  const fg = $<HTMLCanvasElement>(root, "canvas.rc-fg");
  const bctx = bg.getContext("2d")!;
  const ctx = fg.getContext("2d")!;
  const out = (name: string) => $(root, `[data-out="${name}"]`);
  const board = out("board");
  let surface: RaceSurface = RACE_FIRST;
  const runs: Partial<Record<RaceSurface, RaceRun>> = {};
  const fields: Partial<Record<RaceSurface, { field: RaceRun["field"]; grid: number }>> = {};
  let run: RaceRun | undefined;
  let lanesNow: Lane[] = [];
  // The board's rows as the build wrote them, so a name pressed before the recorded run arrives shows as pressed.
  let rows = $$<HTMLElement>(board, "li");
  let step: number = RACE.steps;
  let solo: string | null = null;
  /** A start chosen with the keyboard, not yet raced from. */
  let aim: [number, number] | null = null;
  /** The canvas's width in CSS pixels, read in the ResizeObserver. -1 until then. */
  let cssWidth = -1;

  const win = () => RACE_SURFACES[surface].window;
  const toPx = (a: number, b: number) => {
    const [x0, x1, y0, y1] = win();
    // A racer that flew off is drawn heading out of the plot, not at a coordinate the canvas can't hold.
    const clamp = (v: number) => Math.min(1e5, Math.max(-1e5, v));
    return [clamp(((a - x0) / (x1 - x0)) * fg.width), clamp(((y1 - b) / (y1 - y0)) * fg.height)] as const;
  };

  /* ---------- The contour map ---------- */
  let map: { s: RaceSurface; W: number; H: number; img?: ImageData; more?: (until: number) => boolean } | undefined;
  let slicing = false;
  function prepare() {
    const f = fields[surface];
    if (!f || cssWidth <= 0) return;
    const { width: W, height: H } = bg;
    if (map && map.s === surface && map.W === W && map.H === H) return;
    const m: NonNullable<typeof map> = { s: surface, W, H };
    m.more = (until) => (m.more = contours(f.field, f.grid, (m.img = bctx.createImageData(W, H))))(until);
    map = m;
    bctx.fillStyle = "#0b0918";
    bctx.fillRect(0, 0, W, H);
    slice();
  }
  // Made in the page's idle time, a few milliseconds at a sitting, and promised a sitting at least every 100 ms.
  function slice() {
    if (slicing) return;
    slicing = true;
    const go = (budget: number) => {
      slicing = false;
      const m = map;
      if (!m?.more) return;
      if (m.more(performance.now() + budget)) return slice();
      m.more = undefined;
      if (m === map) bctx.putImageData(m.img!, 0, 0);
    };
    if (typeof requestIdleCallback === "function") requestIdleCallback((d) => go(d.didTimeout ? SLICE : Math.min(SLICE, d.timeRemaining())), { timeout: 100 });
    else setTimeout(() => go(SLICE), 0);
  }

  /* ---------- The paths ---------- */
  function draw() {
    const W = fg.width, H = fg.height;
    ctx.clearRect(0, 0, W, H);
    if (!run) return;
    const u = Math.max(W / 640, (W / (cssWidth || W)) * 0.8);
    // The floor of each valley.
    ctx.strokeStyle = "rgba(255,255,255,.8)";
    ctx.lineWidth = 2 * u;
    ctx.beginPath();
    for (const [ma, mb] of RACE_SURFACES[surface].minima) {
      const [mx, my] = toPx(ma, mb);
      ctx.moveTo(mx - 8 * u, my);
      ctx.lineTo(mx + 8 * u, my);
      ctx.moveTo(mx, my - 8 * u);
      ctx.lineTo(mx, my + 8 * u);
    }
    ctx.stroke();
    // Bevelled joins look the same at this width and cost the rasterizer much less than round ones.
    ctx.lineJoin = "bevel";
    ctx.lineCap = "butt";
    // Last place first, so the leaders are drawn on top; a chosen racer above everyone.
    const order = [...lanesNow].reverse();
    if (solo) order.sort((x, y) => Number(x.r.name === solo) - Number(y.r.name === solo));
    for (const l of order) {
      const k = Math.min(step, l.a.length - 1);
      const dim = solo !== null && l.r.name !== solo;
      ctx.globalAlpha = dim ? 0.18 : 0.92;
      ctx.strokeStyle = l.colour;
      ctx.lineWidth = (l.r.name === solo ? 3 : 1.8) * u;
      ctx.beginPath();
      // A racer that has settled puts hundreds of steps on one spot: a point within a pixel of the last
      // one drawn adds nothing to the line, so it is left out (the last point never is).
      const [x0, x1, y0, y1] = win();
      const sx = W / (x1 - x0), sy = H / (y1 - y0);
      let lx = NaN, ly = NaN;
      for (let i = 0; i <= k; i++) {
        const x = Math.min(1e5, Math.max(-1e5, (l.a[i]! - x0) * sx)), y = Math.min(1e5, Math.max(-1e5, (y1 - l.b[i]!) * sy));
        if (i && i < k && Math.abs(x - lx) + Math.abs(y - ly) < 1) continue;
        if (i) ctx.lineTo(x, y);
        else ctx.moveTo(x, y);
        lx = x;
        ly = y;
      }
      ctx.stroke();
      const [hx, hy] = toPx(l.a[k]!, l.b[k]!);
      ctx.fillStyle = l.colour;
      ctx.beginPath();
      ctx.arc(hx, hy, (l.r.name === solo ? 6 : 4.2) * u, 0, 7);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    // The start, and a start chosen with the keys.
    const ring = (a: number, b: number, dashed: boolean) => {
      const [x, y] = toPx(a, b);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2.2 * u;
      ctx.setLineDash(dashed ? [4 * u, 3 * u] : []);
      ctx.beginPath();
      ctx.arc(x, y, 9 * u, 0, 7);
      ctx.stroke();
      ctx.setLineDash([]);
    };
    ring(run.start[0], run.start[1], false);
    if (aim) ring(aim[0], aim[1], true);
  }

  /** The board at the current step: bars by best f so far, a time on each racer past the line. */
  function paintBoard(final: boolean) {
    for (let i = 0; i < lanesNow.length; i++) {
      const l = lanesNow[i]!, row = rows[i];
      if (!row) continue;
      const k = Math.min(step, l.best.length - 1);
      const bar = row.querySelector<HTMLElement>(".tr i")!;
      const p = progress(l.f0, l.best[k]!, run!.target);
      bar.style.transform = `scaleX(${p.toFixed(4)})`;
      const finished = l.r.reached !== null && l.r.reached <= step;
      const text = finished || final ? raceResult(l.r) : "";
      const rs = row.querySelector(".rs")!;
      if (rs.textContent !== text) rs.textContent = text;
      row.toggleAttribute("data-in", finished);
    }
    const shown = fmt(Math.min(step, run!.steps));
    if (out("step").textContent !== shown) out("step").textContent = shown;
  }

  /* ---------- Playing ---------- */
  let anim = 0;
  let playing = false;
  let elapsed = 0;
  let since = 0;
  let onScreen = false;
  function frame(now: number) {
    const t = Math.min(1, (elapsed + now - since) / PLAY_MS);
    step = Math.round(run!.steps * t * t);
    draw();
    paintBoard(t >= 1);
    if (t < 1) anim = requestAnimationFrame(frame);
    else finish();
  }
  function finish() {
    playing = false;
    root.removeAttribute("data-playing");
    out("summary").textContent = raceSummary(run!);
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
  /** Shows a run: the board in its finishing order, then the race from the start (or at once, with reduced motion). */
  function show(r: RaceRun, play: boolean) {
    cancelAnimationFrame(anim);
    run = r;
    lanesNow = lanesOf(r);
    // The board the build wrote is this run's already.
    if (board.dataset.run !== r.fingerprint || !rows.length) {
      if (board.dataset.run !== r.fingerprint) {
        board.innerHTML = raceRows(r);
        board.dataset.run = r.fingerprint;
      }
      rows = $$<HTMLElement>(board, "li");
    }
    if (solo && !rows.some((row) => row.dataset.name === solo)) solo = null;
    for (const row of rows) setAttr(row.querySelector("button")!, "aria-pressed", String(row.dataset.name === solo));
    setText(out("start"), startText(r.start));
    root.dataset.fp = r.fingerprint;
    if (!play || reduced) {
      playing = false;
      step = r.steps;
      paintBoard(true);
      setText(out("summary"), raceSummary(r));
      // The paths in a frame of their own, apart from the work of taking the run in.
      slot(draw);
      return;
    }
    playing = true;
    root.setAttribute("data-playing", "");
    out("summary").textContent = RACE_SAY.playing(r.start);
    elapsed = 0;
    step = 0;
    paintBoard(false);
    draw();
    resume();
  }

  /* ---------- Asking the engine ---------- */
  let ticket = 0;
  async function raceFrom(s: RaceSurface, start: [number, number]) {
    const mine = ++ticket;
    root.setAttribute("data-busy", "");
    out("summary").textContent = RACE_SAY.racing;
    try {
      const { result } = await call<RaceRun>(raceRequest(s, start, fields[s] ? 0 : RACE.grid));
      if (mine !== ticket) return;
      if (result.field.length) fields[s] = { field: result.field, grid: result.grid };
      runs[s] = result;
      // A start aimed meanwhile on another surface is that surface's, and stays.
      if (s === surface) {
        aim = null;
        prepare();
        show(result, true);
      }
    } catch (error) {
      // Not written over another surface picked meanwhile, whose own run is on show.
      if (mine === ticket && s === surface) out("summary").textContent = problem(error);
    } finally {
      if (mine === ticket) root.removeAttribute("data-busy");
    }
  }
  const round = (v: number) => Math.round(v * 100) / 100;
  fg.addEventListener("click", (e) => {
    const r = fg.getBoundingClientRect();
    const [x0, x1, y0, y1] = win();
    const a = x0 + ((e.clientX - r.left) / r.width) * (x1 - x0);
    const b = y1 - ((e.clientY - r.top) / r.height) * (y1 - y0);
    aim = [round(a), round(b)];
    if (!playing) draw();
    void raceFrom(surface, aim);
  });
  // The keyboard: arrows move a start, Enter races from it, Escape lets it go.
  fg.addEventListener("keydown", (e) => {
    // Alt and the arrows is the browser's back and forward.
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const [x0, x1, y0, y1] = win();
    const nudge: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
    if (nudge[e.key]) {
      e.preventDefault();
      const [da, db] = nudge[e.key]!;
      const from = aim ?? run?.start ?? RACE_SURFACES[surface].start;
      aim = [round(Math.min(x1, Math.max(x0, from[0] + (da * (x1 - x0)) / 40))), round(Math.min(y1, Math.max(y0, from[1] + (db * (y1 - y0)) / 40)))];
      out("start").textContent = RACE_SAY.aimed(aim);
      if (!playing) draw();
    } else if ((e.key === "Enter" || e.key === " ") && aim) {
      e.preventDefault();
      void raceFrom(surface, aim);
    } else if (e.key === "Escape" && aim) {
      aim = null;
      // Back to the start on show, or, while a surface's first run is on its way, the one it is raced from.
      out("start").textContent = startText(run?.start ?? RACE_SURFACES[surface].start);
      if (!playing) draw();
    }
  });
  // A racer's row shows its path alone, or everyone again.
  board.addEventListener("click", (e) => {
    const row = (e.target as Element).closest<HTMLElement>("li[data-name]");
    if (!row) return;
    solo = solo === row.dataset.name ? null : row.dataset.name!;
    for (const r of rows) r.querySelector("button")!.setAttribute("aria-pressed", String(r.dataset.name === solo));
    if (!playing) draw();
  });
  segmented(root, "surface", (v) => {
    surface = v as RaceSurface;
    out("formula").textContent = RACE_SURFACES[surface].formula;
    aim = null;
    map = undefined;
    // A surface whose values haven't come yet has no map to show, and the last surface's mustn't stay under this one's name.
    if (!fields[surface]) bctx.clearRect(0, 0, bg.width, bg.height);
    prepare();
    const known = runs[surface];
    if (known) show(known, true);
    else {
      cancelAnimationFrame(anim);
      playing = false;
      root.removeAttribute("data-playing");
      run = undefined;
      draw();
      // The start this surface is raced from, not the last surface's, while the engine runs it.
      setText(out("start"), startText(RACE_SURFACES[surface].start));
      void raceFrom(surface, RACE_SURFACES[surface].start);
    }
  });

  // Plays only on screen: off screen the race pauses where it is.
  new IntersectionObserver((entries) => {
    onScreen = entries.at(-1)!.isIntersecting;
    if (onScreen) resume();
    else pause();
  }).observe(fg);
  // The observer reports after layout, so reading the width here forces none.
  new ResizeObserver(() => {
    cssWidth = fg.clientWidth;
    const W = Math.round(cssWidth * Math.min(2, devicePixelRatio || 1));
    // Unresized, the map may still be wanted: it waits for a width, and the canvas may already have this one.
    if (!W || (fg.width === W && fg.height === W)) return prepare();
    fg.width = fg.height = bg.width = bg.height = W;
    map = undefined;
    prepare();
    draw();
  }).observe(fg);

  getJson<RaceRun>(config.race).then(
    (recorded) => {
      // A race run in this tab before the file arrived is kept, and so is a surface picked meanwhile:
      // the file fills in only what is missing.
      runs[RACE_FIRST] ??= recorded;
      fields[RACE_FIRST] ??= { field: recorded.field, grid: recorded.grid };
      prepare();
      if (run || surface !== RACE_FIRST) return;
      // The board in the page is this run at its finish; the paths join it, and the race plays once it is in view.
      show(recorded, false);
      let first = true;
      new IntersectionObserver(
        (entries, watch) => {
          if (!entries.at(-1)!.isIntersecting || !first) return;
          first = false;
          watch.disconnect();
          if (run === recorded && !reduced) show(recorded, true);
        },
        { threshold: 0.35 },
      ).observe(fg);
    },
    (error) => {
      out("summary").textContent = problem(error);
    },
  );
}
