/**
 * Newton against gradient descent. The engine computes the surface, both paths, and at each Newton step
 * the exact Hessian; this draws them and asks again wherever the surface is clicked (or from a start moved
 * with the arrow keys, on Enter).
 *
 * The contour map under the paths costs more than everything else in a frame put together, so it is made
 * ahead of time, a few rows at a sitting in the page's idle time, and kept as the pixels each frame starts
 * from; the reveal starts once it is ready. It depends only on the surface's values and the canvas's size,
 * so a click, which keeps both, reuses it, and the other surface's is made too, ready for a switch.
 */
import { call, config } from "../client/engine";
import { SURFACES, newtonReadouts, newtonRequest, type NewtonRun, type Surface } from "../labs";
import { contours } from "./contours";
import { $, getJson, problem, reduced, segmented, setHTML, setText } from "./lib";

const num = (v: number | string) => (typeof v === "number" ? v : Number(v));

/** A surface's contour map at one canvas size, done once `more` is gone. */
interface Contours {
  field: NewtonRun["field"];
  grid: number;
  W: number;
  H: number;
  img?: ImageData;
  more?: (until: number) => boolean;
}
/** How long one sitting of map-making may hold the thread, in milliseconds. */
const SLICE = 4;

export default function newton(root: HTMLElement) {
  const canvas = $<HTMLCanvasElement>(root, ".nt-plot canvas");
  const ctx = canvas.getContext("2d")!;
  const out = (name: string) => $(root, `[data-out="${name}"]`);
  let surface: Surface = "rosenbrock";
  let runs: Partial<Record<Surface, NewtonRun>> = {};
  let anim = 0;
  let shown = 1;
  /** The canvas's width in CSS pixels, read where layout is already done: in the ResizeObserver. -1 until then. */
  let cssWidth = -1;
  let aspect = "";
  /** A start chosen with the keyboard, not yet run from. */
  let aim: [number, number] | null = null;

  const box = () => {
    const [x0, x1, y0, y1] = SURFACES[surface].window;
    return { x0, x1, y0, y1, W: canvas.width, H: canvas.height };
  };
  const toPx = (a: number, b: number) => {
    const { x0, x1, y0, y1, W, H } = box();
    return [((a - x0) / (x1 - x0)) * W, ((y1 - b) / (y1 - y0)) * H] as const;
  };

  /** The backing size a surface's plot gets: its box at up to twice the CSS pixels. A canvas without a width keeps its size. */
  function target(s: Surface) {
    const [x0, x1, y0, y1] = SURFACES[s].window;
    const W = Math.round(cssWidth * Math.min(2, devicePixelRatio || 1));
    return W ? { W, H: Math.round((W * (y1 - y0)) / (x1 - x0)) } : { W: canvas.width, H: canvas.height };
  }
  function size() {
    const [x0, x1, y0, y1] = SURFACES[surface].window;
    const ratio = `${x1 - x0} / ${y1 - y0}`;
    if (ratio !== aspect) canvas.style.aspectRatio = aspect = ratio;
    const { W, H } = target(surface);
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }
  }

  const maps: Partial<Record<Surface, Contours>> = {};
  /** The map made, or under way, for this run at this size. A click's run has the surface's values again, so it finds the last one. */
  function mapFor(s: Surface, run: NewtonRun, W: number, H: number) {
    const m = maps[s];
    if (!m || m.W !== W || m.H !== H || m.grid !== run.grid) return;
    if (m.field !== run.field) {
      if (m.field.length !== run.field.length || m.field.some((v, i) => v !== run.field[i])) return;
      m.field = run.field;
    }
    return m;
  }
  function begin(s: Surface, run: NewtonRun, W: number, H: number): Contours {
    const m: Contours = { field: run.field, grid: run.grid, W, H };
    // Even the setup waits for the first sitting.
    m.more = (until) => (m.more = contours(run.field, run.grid, (m.img = ctx.createImageData(W, H))))(until);
    return (maps[s] = m);
  }
  /** The map for a run at the canvas's size, made on the spot only if none was made ahead (the canvas was just resized). */
  function picture(run: NewtonRun) {
    const m = mapFor(surface, run, canvas.width, canvas.height) ?? begin(surface, run, canvas.width, canvas.height);
    if (m.more) {
      m.more(Infinity);
      m.more = undefined;
    }
    return m.img!;
  }

  /** Starts a map for every surface whose map at its size is missing, and keeps the work going. */
  function prepare() {
    if (cssWidth < 0) return;
    for (const s of Object.keys(runs) as Surface[]) {
      const { W, H } = target(s);
      if (!mapFor(s, runs[s]!, W, H)) begin(s, runs[s]!, W, H);
    }
    schedule();
  }
  // Maps are made in the page's idle time, between frames, so they never hold one up. The surface on show is
  // promised a sitting at least every 100 ms even on a page that is never idle; any other waits for idle time.
  let soon = false, later = false;
  const idle = (then: (budget: number) => void, timeout?: number) => {
    if (typeof requestIdleCallback === "function") requestIdleCallback((d) => then(d.didTimeout ? SLICE : Math.min(SLICE, d.timeRemaining())), { timeout });
    else setTimeout(() => then(SLICE), timeout === undefined ? 50 : 0);
  };
  function schedule() {
    const busy = (Object.keys(maps) as Surface[]).filter((s) => maps[s]!.more);
    if (busy.includes(surface) && !soon) {
      soon = true;
      idle((budget) => {
        soon = false;
        work(performance.now() + budget);
      }, 100);
    } else if (busy.length && !soon && !later) {
      later = true;
      idle((budget) => {
        later = false;
        work(performance.now() + budget);
      });
    }
  }
  function work(until: number) {
    const s = maps[surface]?.more ? surface : (Object.keys(maps) as Surface[]).find((k) => maps[k]!.more);
    if (!s) return;
    const m = maps[s]!;
    if (!m.more!(until)) {
      m.more = undefined;
      if (s === surface) go();
    }
    schedule();
  }

  function draw(run: NewtonRun, t: number) {
    size();
    ctx.putImageData(picture(run), 0, 0);
    const W = canvas.width;
    // Marks scale with the plot, but on a narrow screen they keep at least 80% of their size so the numbers stay legible.
    const dpr = W / (cssWidth || W);
    const u = Math.max(W / 640, dpr * 0.8);
    // The minimum.
    const [mx, my] = toPx(...SURFACES[surface].min);
    ctx.strokeStyle = "rgba(255,255,255,.85)";
    ctx.lineWidth = 2 * u;
    ctx.beginPath();
    ctx.moveTo(mx - 9 * u, my);
    ctx.lineTo(mx + 9 * u, my);
    ctx.moveTo(mx, my - 9 * u);
    ctx.lineTo(mx, my + 9 * u);
    ctx.stroke();
    // Gradient descent: a thin trail, drawn out over the animation.
    const gd = run.gd.slice(0, Math.max(1, Math.ceil(run.gd.length * t)));
    ctx.strokeStyle = "#ff8a2b";
    ctx.lineWidth = 2.2 * u;
    ctx.lineJoin = "round";
    ctx.beginPath();
    gd.forEach(([a, b], i) => {
      const [x, y] = toPx(num(a), num(b));
      if (i) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
    });
    ctx.stroke();
    const [gx, gy] = toPx(num(gd.at(-1)![0]), num(gd.at(-1)![1]));
    ctx.fillStyle = "#ff8a2b";
    ctx.beginPath();
    ctx.arc(gx, gy, 5.5 * u, 0, 7);
    ctx.fill();
    // Newton: numbered stops, revealed one by one.
    const stops = run.newton.slice(0, Math.max(1, Math.ceil(run.newton.length * t)));
    ctx.strokeStyle = "#2fd3b0";
    ctx.lineWidth = 2.6 * u;
    ctx.beginPath();
    stops.forEach((s, i) => {
      const [x, y] = toPx(num(s.at[0]), num(s.at[1]));
      if (i) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
    });
    ctx.stroke();
    ctx.font = `700 ${11 * u}px "JetBrains Mono", ui-monospace, monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const H = canvas.height;
    const m = 24 * u;
    stops.forEach((s, i) => {
      const [px, py] = toPx(num(s.at[0]), num(s.at[1]));
      // A stop beyond the window is pinned inside its edge, with an arrow pointing to where it is.
      const x = Math.min(W - m, Math.max(m, px)), y = Math.min(H - m, Math.max(m, py));
      const off = x !== px || y !== py;
      if (off) {
        const t = Math.atan2(py - y, px - x);
        const tip = (r: number, da = 0) => [x + Math.cos(t + da) * r * u, y + Math.sin(t + da) * r * u] as const;
        ctx.fillStyle = "#2fd3b0";
        ctx.beginPath();
        ctx.moveTo(...tip(20));
        ctx.lineTo(...tip(12.5, 0.55));
        ctx.lineTo(...tip(12.5, -0.55));
        ctx.closePath();
        ctx.fill();
      }
      ctx.fillStyle = i ? "#2fd3b0" : "#fff";
      ctx.beginPath();
      ctx.arc(x, y, 9.5 * u, 0, 7);
      ctx.fill();
      if (off) {
        ctx.strokeStyle = "#05110d";
        ctx.lineWidth = 1.5 * u;
        ctx.stroke();
      }
      ctx.fillStyle = "#05110d";
      ctx.fillText(String(i), x, y + 0.5 * u);
    });
    // A start chosen with the keys, not yet run from: a dashed ring, as the race marks one.
    if (aim) {
      const [ax, ay] = toPx(aim[0], aim[1]);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2.2 * u;
      ctx.setLineDash([4 * u, 3 * u]);
      ctx.beginPath();
      ctx.arc(ax, ay, 9 * u, 0, 7);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  /** A run that plays as soon as its surface's map is ready. */
  let waiting: NewtonRun | undefined;
  /** Whether the reveal is under way: its own frames draw whatever changes meanwhile. */
  let revealing = false;
  function play(run: NewtonRun) {
    cancelAnimationFrame(anim);
    revealing = false;
    waiting = run;
    prepare();
    go();
  }
  function go() {
    const run = waiting;
    if (!run || cssWidth < 0) return;
    const { W, H } = target(surface);
    const m = mapFor(surface, run, W, H);
    if (!m || m.more) return;
    waiting = undefined;
    if (reduced) return draw(run, (shown = 1));
    const start = performance.now();
    const tick = (now: number) => {
      shown = Math.min(1, (now - start) / 1600);
      draw(run, shown);
      if (shown < 1) anim = requestAnimationFrame(tick);
      else revealing = false;
    };
    revealing = true;
    anim = requestAnimationFrame(tick);
  }
  /** Draws the run on show again as it stands, unless the reveal will, or its map isn't ready yet and go() will. */
  function redraw() {
    const run = runs[surface];
    if (run && !waiting && !revealing) draw(run, shown);
  }

  function report(run: NewtonRun) {
    const r = newtonReadouts(run);
    for (const name of ["n-steps", "n-word", "n-f", "g-steps", "g-word", "g-f"] as const) setText(out(name), r[name]);
    setHTML(out("hessian"), r.hessian);
    setText(out("formula"), SURFACES[surface].formula);
    root.toggleAttribute("data-stopped", Boolean(run.stopped));
  }

  function show() {
    const run = runs[surface];
    if (!run) return;
    report(run);
    play(run);
  }

  /* ---------- Asking the engine ---------- */
  let ticket = 0;
  /** Runs both methods from a start on the surface on show, and shows them when they come back. */
  async function runFrom(start: [number, number]) {
    const mine = ++ticket;
    const which = surface;
    root.setAttribute("data-busy", "");
    try {
      const { result } = await call<NewtonRun>(newtonRequest(which, start));
      if (mine !== ticket) return;
      runs[which] = result;
      // A start aimed meanwhile on the other surface is that surface's, and stays.
      if (which === surface) {
        aim = null;
        show();
      }
    } catch (error) {
      // Not written over the other surface's readouts, picked meanwhile.
      if (mine === ticket && which === surface) out("n-f").textContent = problem(error);
    } finally {
      if (mine === ticket) root.removeAttribute("data-busy");
    }
  }
  const round = (v: number) => Math.round(v * 100) / 100;
  canvas.addEventListener("click", (e) => {
    const r = canvas.getBoundingClientRect();
    const [x0, x1, y0, y1] = SURFACES[surface].window;
    const a = x0 + ((e.clientX - r.left) / r.width) * (x1 - x0);
    const b = y1 - ((e.clientY - r.top) / r.height) * (y1 - y0);
    // A click starts from where it lands; a start chosen with the keys is let go.
    if (aim) {
      aim = null;
      redraw();
    }
    void runFrom([round(a), round(b)]);
  });
  // The keyboard, as in the race: the arrows move the start, Enter (or Space) runs from it, Escape lets it go.
  const NUDGE: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
  canvas.addEventListener("keydown", (e) => {
    // Alt and the arrows is the browser's back and forward.
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const [x0, x1, y0, y1] = SURFACES[surface].window;
    const nudge = NUDGE[e.key];
    if (nudge) {
      e.preventDefault();
      // From the start on show: Newton's first stop.
      const first = runs[surface]?.newton[0]?.at;
      const from = aim ?? (first ? [num(first[0]), num(first[1])] : SURFACES[surface].start);
      aim = [
        round(Math.min(x1, Math.max(x0, from[0] + (nudge[0] * (x1 - x0)) / 40))),
        round(Math.min(y1, Math.max(y0, from[1] + (nudge[1] * (y1 - y0)) / 40))),
      ];
      redraw();
    } else if ((e.key === "Enter" || e.key === " ") && aim) {
      e.preventDefault();
      void runFrom(aim);
    } else if (e.key === "Escape" && aim) {
      aim = null;
      redraw();
    }
  });
  segmented(root, "surface", (v) => {
    surface = v as Surface;
    aim = null;
    show();
  });
  // The observer reports after layout, so reading the width here forces none.
  new ResizeObserver(() => {
    cssWidth = canvas.clientWidth;
    if (!waiting && runs[surface]) draw(runs[surface]!, shown);
    prepare();
    go();
  }).observe(canvas);
  getJson<Record<Surface, NewtonRun>>(config.newton).then(
    (recorded) => {
      // A run started with a click before the file arrived is kept, and stays on show.
      const clicked = runs[surface];
      runs = { ...recorded, ...runs };
      if (clicked) prepare();
      else show();
    },
    (error) => {
      out("n-f").textContent = problem(error);
    },
  );
}
