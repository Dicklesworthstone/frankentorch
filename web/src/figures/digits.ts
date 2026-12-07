/**
 * The digits lab: a network trained on real handwriting, a pad to draw on, and the network's answer
 * with the gradient of that answer at each pixel. Training and every prediction run in the engine.
 */
import { call, config } from "../client/engine";
import { DIGITS_SAY, PICKED, UNREAD, accuracyCurve, confusionGrid, digitsRequest, fmt, pct, unpackDigits, type Digits, type DigitsRun, type Prediction } from "../labs";
import { $, $$, blocked, getJson, hold, problem, setText, whenIdle } from "./lib";

/** The newest network, for the downloads figure, which may mount before or after this one. */
export const latest: { run?: DigitsRun } = {};
const num = (v: number | string) => (typeof v === "number" ? v : Number(v));

export default function digits(root: HTMLElement) {
  const out = (name: string) => $(root, `[data-out="${name}"]`);
  const pad = $<HTMLCanvasElement>(root, ".pad canvas");
  // Read back a few times a second while a stroke goes on: kept in memory, each read is a copy, not a wait on the GPU.
  const ctx = pad.getContext("2d", { willReadFrequently: true })!;
  const seen = $<HTMLCanvasElement>(root, '[data-view="seen"]');
  const grad = $<HTMLCanvasElement>(root, '[data-view="grad"]');
  const trainBtn = $<HTMLButtonElement>(root, '[data-act="train"]');
  let run: Pick<DigitsRun, "weights" | "predicted" | "fingerprint" | "confusion" | "curve"> | undefined;
  let data: { train: Digits; test: Digits } | undefined;
  let runs = 0;
  let recordedFp = "";

  // The pad: strokes in white on the dark, scaled to the canvas's pixels.
  let drawing = false;
  let inked = false;
  let last: [number, number] | null = null;
  let shownTest: number | null = null;
  // Sizing the canvas wipes it. What it showed is put back at the new size, so turning a phone or resizing
  // the window keeps the test digit or the drawing on the pad, with its reading beside it.
  const resize = () => {
    const px = Math.round(pad.clientWidth * Math.min(2, devicePixelRatio || 1));
    if (!px || pad.width === px) return;
    let ink: HTMLCanvasElement | null = null;
    if (inked && shownTest === null) {
      ink = document.createElement("canvas");
      ink.width = pad.width;
      ink.height = pad.height;
      ink.getContext("2d")!.drawImage(pad, 0, 0);
    }
    // A stroke under way goes on from the same spot on the pad, at the new size.
    if (last) last = [(last[0] * px) / pad.width, (last[1] * px) / pad.height];
    pad.width = pad.height = px;
    ctx.fillStyle = "#050806";
    ctx.fillRect(0, 0, px, px);
    if (shownTest !== null) paintTest(shownTest);
    else if (ink) ctx.drawImage(ink, 0, 0, px, px);
  };
  function clear(update = true) {
    ctx.fillStyle = "#050806";
    ctx.fillRect(0, 0, pad.width, pad.height);
    inked = false;
    shownTest = null;
    if (update) {
      // An answer still on its way is for what was just wiped: it must not fill the read-out again.
      asking++;
      paintSmall(seen, null);
      paintSmall(grad, null);
      setText(out("top"), UNREAD.top);
      setText(out("conf"), UNREAD.conf);
      for (const li of $$(root, '[data-out="probs"] li')) {
        li.querySelector("i")!.style.setProperty("--p", "0");
        li.classList.remove("on");
      }
    }
  }
  const at = (e: PointerEvent): [number, number] => {
    const r = pad.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * pad.width, ((e.clientY - r.top) / r.height) * pad.height];
  };
  // One pen at a time: the primary pointer, pressed with its main button. A second finger would otherwise
  // join the two strokes with a line, and a right click would start a stroke its context menu can leave
  // unfinished.
  pad.addEventListener("pointerdown", (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    if (shownTest !== null) clear();
    drawing = true;
    last = at(e);
    pad.setPointerCapture(e.pointerId);
    stroke(last, last);
  });
  pad.addEventListener("pointermove", (e) => {
    if (!drawing || !last || !e.isPrimary) return;
    const p = at(e);
    stroke(last, p);
    last = p;
    soon();
  });
  const end = (e: PointerEvent) => {
    if (!drawing || !e.isPrimary) return;
    drawing = false;
    last = null;
    // The read due mid-stroke would only send the same drawing again.
    clearTimeout(timer);
    timer = 0;
    void predict(counts());
  };
  pad.addEventListener("pointerup", end);
  pad.addEventListener("pointercancel", end);
  // A stroke whose pointer the pad loses without an up or a cancel ends too, or the pen would stay down.
  pad.addEventListener("lostpointercapture", end);
  function stroke(a: [number, number], b: [number, number]) {
    ctx.strokeStyle = "#f4f7f5";
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.lineWidth = pad.width * 0.075;
    ctx.beginPath();
    ctx.moveTo(...a);
    ctx.lineTo(...b);
    ctx.stroke();
    inked = true;
  }

  /**
   * The drawing as the dataset's 64 counts: fit the ink's bounding box into 32 × 32 (as the scans were
   * normalized), threshold to a bitmap, and count the inked pixels in each 4 × 4 block.
   */
  function counts(): number[] | null {
    if (!inked) return null;
    const W = pad.width;
    const img = ctx.getImageData(0, 0, W, W).data;
    let x0 = W, y0 = W, x1 = -1, y1 = -1;
    for (let y = 0; y < W; y++)
      for (let x = 0; x < W; x++)
        if (img[(y * W + x) * 4]! > 128) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
    if (x1 < 0) return null;
    const side = Math.max(x1 - x0, y1 - y0) + 1;
    const small = document.createElement("canvas");
    small.width = small.height = 32;
    const s = small.getContext("2d", { willReadFrequently: true })!;
    s.fillStyle = "#000";
    s.fillRect(0, 0, 32, 32);
    s.imageSmoothingQuality = "high";
    const k = 32 / side;
    s.drawImage(pad, x0, y0, x1 - x0 + 1, y1 - y0 + 1, ((side - (x1 - x0 + 1)) / 2) * k, ((side - (y1 - y0 + 1)) / 2) * k, (x1 - x0 + 1) * k, (y1 - y0 + 1) * k);
    const bits = s.getImageData(0, 0, 32, 32).data;
    const c = new Array<number>(64).fill(0);
    for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) if (bits[(y * 32 + x) * 4]! > 90) c[(y >> 2) * 8 + (x >> 2)]!++;
    return c;
  }

  // While a stroke goes on, the answer follows it a few times a second.
  let timer = 0;
  const soon = () => {
    if (timer) return;
    timer = window.setTimeout(() => {
      timer = 0;
      void predict(counts());
    }, 140);
  };

  /** An 8 × 8 view: the counts in grey, or the gradient in two colours. */
  function paintSmall(c: HTMLCanvasElement, values: number[] | null, diverging = false) {
    const g = c.getContext("2d")!;
    const img = g.createImageData(8, 8);
    const max = values ? Math.max(1e-12, ...values.map(Math.abs)) : 1;
    for (let i = 0; i < 64; i++) {
      const v = values ? values[i]! / (diverging ? max : 16) : 0;
      const [r, gr, b] = !diverging ? [v * 240 + 6, v * 244 + 8, v * 240 + 6] : v >= 0 ? [6 + v * 41, 8 + v * 203, 6 + v * 170] : [6 - v * 249, 8 - v * 105, 6 - v * 37];
      img.data.set([r, gr, b, 255], i * 4);
    }
    g.putImageData(img, 0, 0);
  }

  let asking = 0;
  async function predict(image: number[] | null, truth?: number) {
    if (!image || !run) return;
    const mine = ++asking;
    paintSmall(seen, image);
    try {
      const { result } = await call<Prediction>({ op: "digits_predict", weights: run.weights, image });
      if (mine !== asking) return;
      const probs = result.probs.map(num);
      out("top").textContent = String(result.top);
      const p = probs[result.top]!;
      out("conf").textContent = `${p > 0.999 ? ">99.9%" : pct(p)} sure${truth === undefined ? "" : truth === result.top ? `, and it is a ${truth}` : `; it is a ${truth}`}`;
      $$(root, '[data-out="probs"] li').forEach((li, i) => {
        li.querySelector("i")!.style.setProperty("--p", probs[i]!.toFixed(4));
        li.classList.toggle("on", i === result.top);
      });
      paintSmall(grad, result.saliency.map(num), true);
    } catch (error) {
      if (mine === asking) out("conf").textContent = problem(error);
    }
  }

  /** Draws test digit `i` on the pad as its 8 × 8 counts, and returns the counts. */
  function paintTest(i: number) {
    const px = data!.test.x.slice(i * 64, i * 64 + 64);
    const W = pad.width;
    ctx.fillStyle = "#050806";
    ctx.fillRect(0, 0, W, W);
    const cell = W / 10;
    for (let k = 0; k < 64; k++) {
      const v = px[k]! / 16;
      ctx.fillStyle = `rgba(244,247,245,${v.toFixed(3)})`;
      ctx.fillRect(cell + (k % 8) * cell, cell + Math.floor(k / 8) * cell, cell, cell);
    }
    return px;
  }

  /** A test digit on the pad, and what the network reads it as. */
  function showTest(i: number) {
    if (!data) return;
    const px = paintTest(i);
    inked = false;
    shownTest = i;
    void predict(px, data.test.y[i]);
  }

  // The confusion matrix: a square lists the test digits in it; a thumbnail puts one on the pad.
  function wireMatrix() {
    for (const b of $$<HTMLButtonElement>(root, ".cm-cell[data-t]"))
      b.addEventListener("click", () => {
        if (!data || !run) return;
        const t = Number(b.dataset.t), p = Number(b.dataset.p);
        const hits: number[] = [];
        run.predicted.forEach((q, i) => q === p && data!.test.y[i] === t && hits.push(i));
        const box = out("examples");
        box.replaceChildren();
        const head = document.createElement("p");
        head.className = "micro";
        head.textContent = DIGITS_SAY.picked(t, p, hits.length);
        box.append(head);
        const row = document.createElement("div");
        row.className = "thumbs";
        for (const i of hits.slice(0, PICKED)) {
          const tb = document.createElement("button");
          tb.type = "button";
          tb.className = "thumb";
          tb.setAttribute("aria-label", `Test digit ${i + 1}, a ${t}: put it on the pad`);
          const c = document.createElement("canvas");
          c.width = c.height = 8;
          paintSmall(c, data.test.x.slice(i * 64, i * 64 + 64));
          tb.append(c);
          tb.addEventListener("click", () => showTest(i));
          row.append(tb);
        }
        box.append(row);
        // From the first square pressed on, the room for a square's digits stays, through other squares and new runs.
        root.setAttribute("data-picked", "");
        for (const o of $$(root, ".cm-cell")) o.classList.toggle("picked", o === b);
      });
  }

  function showRun(r: Pick<DigitsRun, "weights" | "predicted" | "fingerprint" | "confusion" | "curve">) {
    run = r;
    const lastPoint = r.curve.at(-1)!;
    out("test").textContent = pct(lastPoint.test);
    out("train").textContent = pct(lastPoint.train);
    out("right").textContent = fmt(r.confusion.reduce((n, row, i) => n + row[i]!, 0));
    out("curve").innerHTML = accuracyCurve(r);
    $(root, ".cm").outerHTML = confusionGrid(r);
    out("examples").replaceChildren();
    wireMatrix();
    for (const fp of $$(root, '[data-out="fp"]')) fp.textContent = r.fingerprint;
  }

  trainBtn.addEventListener("click", async () => {
    if (blocked(trainBtn) || !data) return;
    hold(trainBtn, true);
    root.setAttribute("data-busy", "");
    out("status").textContent = DIGITS_SAY.training(data.train.y.length);
    try {
      const { result, ms } = await call<DigitsRun>(digitsRequest(data.train, data.test));
      runs++;
      showRun(result);
      out("ms").textContent = `${(ms / 1000).toFixed(2)} s`;
      out("ms-what").textContent = DIGITS_SAY.stepsHere;
      out("status").innerHTML = DIGITS_SAY.done(runs, ms, result.fingerprint === recordedFp);
      latest.run = result;
      document.dispatchEvent(new CustomEvent("ft:digits", { detail: result }));
      if (shownTest !== null) showTest(shownTest);
      else void predict(counts());
    } catch (error) {
      out("status").textContent = DIGITS_SAY.failed(problem(error));
    } finally {
      hold(trainBtn, false);
      root.removeAttribute("data-busy");
    }
  });
  $(root, '[data-act="clear"]').addEventListener("click", () => clear());
  $(root, '[data-act="sample"]').addEventListener("click", () => data && showTest(Math.floor(Math.random() * data.test.y.length)));

  new ResizeObserver(resize).observe(pad);
  resize();
  clear();
  wireMatrix();
  Promise.all([getJson<DigitsRun>(config.lab), getJson<{ train: { x: string; y: string }; test: { x: string; y: string } }>(config.digits)]).then(
    ([recorded, packed]) => {
      // The training set, two thirds of the digits, is wanted only to train: it is unpacked the first time
      // it is, or before that in idle time, rather than as the figure opens mid-scroll.
      let train: Digits | undefined;
      data = {
        test: unpackDigits(packed.test),
        get train() {
          return (train ??= unpackDigits(packed.train));
        },
      };
      whenIdle(() => data!.train);
      recordedFp = recorded.fingerprint;
      if (!run) run = recorded;
      // A drawing begun before the files arrived is kept, and read now; otherwise the pad opens on a test digit.
      if (inked) void predict(counts());
      else showTest(0);
    },
    (error) => {
      out("status").textContent = DIGITS_SAY.unloaded(problem(error));
    },
  );
}
