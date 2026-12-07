/**
 * The lab: real data trained and examined in the browser by the engine. A digit classifier on real
 * handwriting (draw your own), its weights as files PyTorch loads, and Newton's method with exact
 * Hessians. The build renders the run it recorded, so every number is on the page before any script runs.
 */
import { codebox } from "../code";
import { SOURCE } from "../digits";
import * as facts from "../facts";
import { escape } from "../layout";
import {
  DIGITS,
  DIGITS_SAY,
  FAMILIES,
  FILTER,
  FILTER_FIRST,
  FILTER_IMAGES,
  FILTER_SAY,
  GD_STEPS,
  KERNELS,
  kernelCaption,
  LOSS_DECADES,
  PICKED,
  PYTORCH_CHECK,
  RACE,
  RACERS,
  RACE_FIRST,
  RACE_SAY,
  RACE_SURFACES,
  SURFACES,
  UNREAD,
  accuracyCurve,
  confusionGrid,
  filterReadouts,
  filterSummary,
  fmt,
  kernelCells,
  lossPath,
  newtonReadouts,
  pct,
  raceRows,
  raceSummary,
  startText,
  type Digits,
  type DigitsRun,
  type FilterRun,
  type KernelName,
  type NewtonRun,
  type Prediction,
  type RaceRun,
  type RaceSurface,
  type ScheduleDetail,
  type ScheduleRun,
  type Surface,
} from "../labs";
import { chapterClose, chapterOpen, copy, figure, icon, section, seg, sized, type Chapter } from "../parts";

export interface LabInput {
  digits: DigitsRun;
  test: Digits;
  trainCount: number;
  newton: Record<Surface, NewtonRun>;
  /** Every optimizer racing on the first surface, with its contours. */
  race: RaceRun;
  /** The filter lab's first run: the handwriting through the Sobel kernel. */
  filter: FilterRun;
  /** Every scheduler at the default period; the API chapter shows it. */
  schedules: ScheduleRun;
  /** Each scheduler's detail at its longest over every period, for the room the figure keeps. */
  scheduleRoom: ScheduleDetail[];
  /** The recorded network as files under /assets/. */
  files: { safetensors: string; onnx: string };
  /** The recorded network's answer for the test set's first digit. */
  sample: Prediction;
}

// The race's copy, here and on the overview's card, says "fifteen optimizers" in words. build.ts checks that
// the race runs every optimizer in ft-optim; this stops the build if their number changes under the words.
if (facts.optimizers.length !== 15) throw Error(`lab: ft-optim has ${facts.optimizers.length} optimizers; the copy says fifteen`);

const chapter: Chapter = {
  id: "lab",
  label: "The lab",
  short: "Lab",
  colour: "#a78bfa",
  title: "Real data, *trained in your tab*.",
  thesis:
    "Everything in this chapter is the FrankenTorch crates compiled to WebAssembly, running here: a network that learns to read real handwriting in about a second, weights you can load straight into PyTorch, a convolution that learns a filter back from its output, exact second derivatives, and all fifteen optimizers racing.",
  sections: [
    ["digits", "Teach it to read"],
    ["weights", "Take it to PyTorch"],
    ["filter", "Learn a filter"],
    ["newton", "Second derivatives, exactly"],
    ["race", "Fifteen optimizers, one race"],
  ],
};

/** How many decimal places the recorded run got every weight right to. */
function decimals(run: FilterRun) {
  const gap = Number(run.gaps.at(-1));
  const places = Math.floor(-Math.log10(gap));
  if (!(places >= 3)) throw Error(`lab: the recorded filter run is only within ${gap} of the kernel; the kicker promises more`);
  const words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"];
  return words[places] ?? String(places);
}

/** The formula over a plot, `first` on show, with room kept for the longest of `all`: switching surfaces moves nothing. */
const formulaLine = (first: string, all: string[]) =>
  sized({ className: "nt-formula" }, `f(a, b) = <span data-out="formula">${escape(first)}</span>`, all.map((f) => `f(a, b) = ${escape(f)}`));

function filterFigure(o: LabInput) {
  const run = o.filter;
  const end = filterReadouts(run, run.losses.length - 1);
  const scale = Math.max(...run.kernel.map(Math.abs));
  const kernels = (Object.keys(KERNELS) as KernelName[]).map((k) => [k, KERNELS[k].label] as [string, string]);
  const pic = (name: string, n: number, caption: string, label: string) =>
    `<figure class="fl-pic"><canvas data-pic="${name}" width="${run.width}" height="${run.height}" role="img" aria-label="${label}"></canvas><figcaption><b>${n}</b><span>${caption}</span></figcaption></figure>`;
  const [top, bottom] = LOSS_DECADES;
  const grid = Array.from({ length: Math.floor((top - bottom) / 5) + 1 }, (_, i) => {
    const y = (4 + ((i * 5) / (top - bottom)) * 92).toFixed(1);
    return `<path d="M0 ${y}H300"/>`;
  }).join("");
  return figure({
    name: "filter",
    todo: "Pick a picture and a kernel to learn back",
    kind: "live",
    className: "fig-filter",
    body: `<div class="fl-top">${seg("image", "Picture", FILTER_IMAGES, FILTER_FIRST.image)}${seg("kernel", "Kernel", kernels, FILTER_FIRST.kernel)}</div>
<div class="fl">
<div class="fl-pics">
${pic("input", 1, "The picture", "The picture, in grey")}
${pic("target", 2, sized({ tag: "span", wrap: "span", className: "", attrs: 'data-out="long"' }, kernelCaption(FILTER_FIRST.kernel), (Object.keys(KERNELS) as KernelName[]).map(kernelCaption)), "The picture through the real kernel: what the model must match")}
${pic("learned", 3, "The kernel it learned", "The picture through the kernel FrankenTorch has learned so far")}
</div>
<div class="fl-side">
<div class="fl-ks">
<div class="fl-k"><p class="micro">Real kernel</p><div class="kgrid" data-out="target-k">${kernelCells(run.kernel)}</div></div>
<span class="fl-arrow" aria-hidden="true">${icon("right")}</span>
<div class="fl-k"><p class="micro">Learned, step <span data-out="step">${end.step}</span></p><div class="kgrid" data-out="learned">${kernelCells(end.learned, scale)}</div></div>
</div>
<div class="fl-stats">
<div><p class="micro">Loss</p><b data-out="loss">${end.loss}</b><span>mean squared error</span></div>
<div><p class="micro">Weight error</p><b data-out="gap">${end.gap}</b><span>worst of the nine</span></div>
<div><p class="micro">Training</p><b>${fmt(FILTER.steps)}</b><span>steps of Adam</span></div>
</div>
<div class="fl-loss"><p class="micro">Loss over ${fmt(FILTER.steps)} steps, log scale, 10 to 10⁻²⁴</p><svg viewBox="0 0 300 100" preserveAspectRatio="none" aria-hidden="true"><defs><clipPath id="fl-clip"><rect x="0" y="0" width="300" height="100"/></clipPath></defs><g class="gl">${grid}</g><path class="ln" clip-path="url(#fl-clip)" d="${lossPath(run.losses)}"/></svg></div>
<div class="lab-actions"><button type="button" class="btn sm" data-act="again">${icon("redo")}New random start</button>${sized(
      { className: "lab-status", attrs: 'data-out="status" aria-live="polite"' },
      filterSummary(run, FILTER_FIRST.kernel),
      [
        FILTER_SAY.training,
        FILTER_SAY.learning,
        // Every kernel, found or only matched, with the longest numbers a run writes and a time.
        ...(Object.keys(KERNELS) as KernelName[]).flatMap((k) =>
          [true, false].map((found) => FILTER_SAY.done(k, found, { loss: "8.8e-18", gap: "8.8e-18", step: fmt(FILTER.steps) }, 8888)),
        ),
      ],
    )}</div>
</div>
</div>`,
    note: `One \`Conv2d(1, 1, 3, padding=1)\` kernel from random numbers, trained with \`tensor_conv2d\`, \`tensor_mse_loss\`, \`tensor_backward\` and Adam at ${FILTER.lr}. It sees the two pictures, never the kernel. Pictures: the first 49 test digits of the lab's handwriting, and the mascot from FrankenTorch's own illustration.`,
  });
}

function raceFigure(o: LabInput) {
  const run = o.race;
  const surfaces = (Object.keys(RACE_SURFACES) as RaceSurface[]).map((s) => [s, RACE_SURFACES[s].label] as [string, string]);
  const families = FAMILIES.map(([f, label]) => {
    const colours = RACERS.filter((r) => r.family === f).map((r) => r.colour);
    return `<span class="lg"><span class="sw" style="background:linear-gradient(90deg,${colours.join(",")})"></span>${label}</span>`;
  }).join("");
  const steps = fmt(run.steps);
  // The line over the board, with the start written in it; the room under it is for a start aimed with the keys.
  const head = (step: string, start: string) => `<span>Step ${step} of ${steps}</span><span>from ${start}</span><span>finish <b class="f">f &lt; 10⁻⁴</b></span>`;
  const longest = RACERS.map((r) => r.name).reduce((a, b) => (b.length > a.length ? b : a));
  return figure({
    name: "race",
    todo: "Tap the surface to race them from there",
    kind: "live",
    className: "fig-race",
    body: `<div class="nt-top">${seg("surface", "Surface", surfaces, RACE_FIRST)}${formulaLine(RACE_SURFACES[RACE_FIRST].formula, Object.values(RACE_SURFACES).map((s) => s.formula))}</div>
<div class="rc">
<div class="rc-plot"><canvas class="rc-bg" width="640" height="640" aria-hidden="true"></canvas><canvas class="rc-fg" width="640" height="640" tabindex="0" aria-label="Contours of the surface with every optimizer's path. Tap or click to race from that point; with the keyboard, the arrow keys move the start and Enter races."></canvas><noscript><p>The plot needs JavaScript.</p></noscript></div>
<div class="rc-side">
${sized({ className: "rc-head micro" }, head(`<b data-out="step">${steps}</b>`, `<b data-out="start">${startText(run.start)}</b>`), [head(`<b>${steps}</b>`, `<b>${RACE_SAY.aimed(RACE_SAY.widest)}</b>`)])}
<ol class="rc-board" data-out="board" data-run="${run.fingerprint}" aria-label="Standings">${raceRows(run)}</ol>
<p class="rc-legend">${families}</p>
${sized({ className: "rc-sum", attrs: 'data-out="summary" aria-live="polite"' }, raceSummary(run), [
  RACE_SAY.racing,
  RACE_SAY.playing(RACE_SAY.widest),
  // The longest name, first or only closest, with the most digits a race writes.
  RACE_SAY.won(longest, run.steps, run.racers.length, run.racers.length),
  RACE_SAY.closest(longest, run.steps, "8.8e+88"),
])}
</div>
</div>`,
    note: `${fmt(RACE.steps)} steps each of ft-optim's own \`step\` on gradients from \`tensor_backward\` (LBFGS through its closure). Each races at its best step size for that surface, from a sweep this engine ran; the rest is PyTorch's defaults, with momentum 0.9 for SGD; LBFGS takes one iteration a step, with a strong-Wolfe line search. Press a name to see its path alone.`,
  });
}


function digitsFigure(o: LabInput) {
  const run = o.digits;
  const last = run.curve.at(-1)!;
  const right = run.confusion.reduce((n, row, i) => n + row[i]!, 0);
  return figure({
    name: "digits",
    todo: "Train it, then draw a digit",
    kind: "live",
    className: "fig-digits",
    body: `<div class="lab">
<div class="lab-train">
<div class="lab-stats">
<div class="big"><p class="micro">Test accuracy</p><b data-out="test">${pct(last.test)}</b><span><span data-out="right">${fmt(right)}</span> of ${fmt(o.test.y.length)} unseen digits</span></div>
<div><p class="micro">Training</p><b data-out="train">${pct(last.train)}</b><span>${fmt(o.trainCount)} digits</span></div>
<div><p class="micro">Time</p><b data-out="ms">≈ 1 s</b>${sized({ tag: "span", wrap: "span", className: "", attrs: 'data-out="ms-what"' }, DIGITS_SAY.steps, [DIGITS_SAY.stepsHere])}</div>
</div>
<div class="curve-box"><p class="micro"><span class="lg"><span class="key test"></span>test</span><span class="lg"><span class="key train"></span>training</span><span>accuracy, 80% to 100%, over ${DIGITS.steps} steps</span></p><div data-out="curve">${accuracyCurve(run)}</div></div>
<div class="lab-actions"><button type="button" class="btn go sm" data-act="train">${icon("redo")}Train it again in this tab</button>${sized(
      { className: "lab-status", attrs: 'data-out="status" aria-live="polite"' },
      DIGITS_SAY.recorded(`<code data-out="fp">${run.fingerprint}</code>`),
      [DIGITS_SAY.training(o.trainCount), DIGITS_SAY.done(88, 8888, true), DIGITS_SAY.done(88, 8888, false)],
    )}</div>
<div class="cm-box"><p class="micro">Every test digit, by what it was and what the network read. Press a square to see those digits.</p>${confusionGrid(run)}${sized({ tag: "div", className: "cm-pick", attrs: 'data-out="examples" aria-live="polite"' }, "", [
      // A square's digits at their most: the longest heading and a full set of thumbnails.
      `<p class="micro">${DIGITS_SAY.picked(8, 8, 888)}</p><div class="thumbs">${'<span class="thumb"><canvas width="8" height="8"></canvas></span>'.repeat(PICKED)}</div>`,
    ])}</div>
</div>
<div class="lab-draw">
<p class="micro">Draw a digit, 0 to 9</p>
<div class="pad"><canvas width="320" height="320" aria-label="Drawing pad: draw a digit with a mouse, a finger or a pen"></canvas><noscript><p>The pad needs JavaScript.</p></noscript></div>
<div class="btnrow"><button type="button" class="btn sm" data-act="clear">${icon("cross")}Clear</button><button type="button" class="btn sm" data-act="sample">${icon("redo")}A test digit</button></div>
<div class="read-out">
<div class="answer"><p class="micro">It reads</p><b data-out="top">${UNREAD.top}</b><span data-out="conf">${UNREAD.conf}</span></div>
<ol class="probs" data-out="probs">${Array.from({ length: 10 }, (_, i) => `<li><span>${i}</span><i style="--p:0"></i></li>`).join("")}</ol>
</div>
<div class="views">
<figure class="mini"><canvas width="8" height="8" data-view="seen" aria-hidden="true"></canvas><figcaption>What it sees: 8 × 8 counts</figcaption></figure>
<figure class="mini"><canvas width="8" height="8" data-view="grad" aria-hidden="true"></canvas><figcaption>The gradient: <i class="up">more ink helps</i> <i class="down">hurts</i></figcaption></figure>
</div>
</div>
</div>`,
    foot: `<div class="spec"><p class="micro">The network, as PyTorch's <code>nn.Sequential</code></p>
<ol class="net" aria-label="64 pixel counts in, Linear(64, ${run.hidden}), ReLU, Linear(${run.hidden}, 10), 10 digit scores out">
<li class="io"><b>64</b><span>pixel counts</span></li><li><code>Linear(64, ${run.hidden})</code></li><li><code>ReLU</code></li><li><code>Linear(${run.hidden}, 10)</code></li><li class="io"><b>10</b><span>digit scores</span></li></ol>
<ul class="spec-tags"><li><b>${fmt(run.parameters)}</b> parameters</li><li>${copy("`cross_entropy_loss` and `Adam`")}</li><li>${copy("Gradient view: one `tensor_backward` from the winning logit to the pixels")}</li></ul></div>
<p class="credit">${copy(`Data: “${SOURCE.title}”, ${SOURCE.authors}, ${SOURCE.where}, [${SOURCE.license}](${SOURCE.url}).`)}</p>`,
  });
}

function weightsFigure(o: LabInput) {
  const kb = (b64: string) => `${(Math.round((b64.length * 3) / 4 / 102.4) / 10).toFixed(1)} KB`;
  const tensors = o.digits.weights
    .map((w) => `<li><code>${escape(w.name)}</code><span>[${w.shape.join(", ")}]</span><span>F64</span></li>`)
    .join("");
  // The first digit of the test set, as the dataset gives it, and what the trained network reads.
  const first = o.test.x.slice(0, 64);
  const rows = Array.from({ length: 4 }, (_, i) => `    ${first.slice(i * 16, i * 16 + 16).join(", ")},`).join("\n");
  const python = `import torch
from safetensors.torch import load_file

model = torch.nn.Sequential(
    torch.nn.Linear(64, ${o.digits.hidden}), torch.nn.ReLU(), torch.nn.Linear(${o.digits.hidden}, 10)
)
model.load_state_dict(load_file("frankentorch-digits.safetensors"))

pixels = [  # the test set's first digit: 8 × 8 counts, 0 to 16
${rows}
]
x = torch.tensor(pixels, dtype=torch.float32) / 16
print(model(x).argmax().item())  # ${o.digits.predicted[0]}`;
  const file = (kind: "safetensors" | "onnx", what: string) =>
    `<a class="file" data-file="${kind}" href="${o.files[kind]}" download="frankentorch-digits.${kind}"><span class="file-ic" aria-hidden="true">${icon("out")}</span><span class="file-name">frankentorch-digits.${kind}</span><span class="file-meta"><span data-out="${kind}-size">${kb(o.digits[kind])}</span> · ${what}</span></a>`;
  const c = PYTORCH_CHECK;
  // The section's kicker says PyTorch reads every test digit as FrankenTorch does.
  if (c.agree !== o.test.y.length) throw Error(`lab: PyTorch agreed on ${c.agree} of ${o.test.y.length} test digits; the kicker says every one`);
  const proof = `<div class="proof"><p class="micro">Checked in PyTorch ${c.torch} and onnxruntime ${c.onnxruntime}</p>
<div class="proof-row">${icon("check")}<b>${fmt(c.agree)} of ${fmt(o.test.y.length)}</b><span>test digits get the same answer in PyTorch as in FrankenTorch</span></div>
<div class="proof-row">${icon("check")}<b>${c.gap}</b><span>largest gap between the ONNX file's logits in onnxruntime and PyTorch's</span></div></div>`;
  return figure({
    name: "weights",
    todo: "Download the trained network",
    kind: "live",
    className: "fig-weights",
    body: `<div class="exp">
<div class="exp-files">${file("safetensors", "PyTorch's keys")}${file("onnx", "MatMul, Add, Relu")}
<ul class="tensors"><li class="head"><span>Tensor</span><span>Shape</span><span>Type</span></li>${tensors}</ul>
<p class="exp-fp">Weights fingerprint <code data-out="fp">${o.digits.fingerprint}</code>: the same bits on every run, in every browser.</p></div>
<div class="exp-run">${codebox({ label: "Python · load it into PyTorch", source: python, lang: "python" })}${proof}</div>
</div>`,
    note: "Both files come from `ft-serialize`, compiled into the page: `save_safetensors_to_bytes` and `export_sequential_onnx_to_bytes`. Train again and they are written in this tab; until then, the links serve the network the build trained.",
  });
}

function newtonFigure(o: LabInput) {
  const runs = o.newton;
  const tabs = seg("surface", "Surface", (Object.keys(SURFACES) as Surface[]).map((s) => [s, SURFACES[s].label]), "rosenbrock");
  const r = newtonReadouts(runs.rosenbrock);
  return figure({
    name: "newton",
    todo: "Tap or click the surface to start from there",
    kind: "live",
    className: "fig-newton",
    body: `<div class="nt-top">${tabs}${formulaLine(SURFACES.rosenbrock.formula, Object.values(SURFACES).map((s) => s.formula))}</div>
<div class="nt">
<div class="nt-plot"><canvas width="640" height="640" tabindex="0" aria-label="Contours of the surface, with Newton's path in teal and gradient descent's in orange. Tap or click to start both from that point; with the keyboard, the arrow keys move the start and Enter runs from it."></canvas><noscript><p>The plot needs JavaScript.</p></noscript></div>
<div class="nt-side">
<div class="nt-card newton"><p class="micro"><span class="key nt-key-n"></span>Newton, exact Hessian</p><b><span data-out="n-steps">${r["n-steps"]}</span> <span data-out="n-word">${r["n-word"]}</span></b><span>to f = <span data-out="n-f">${r["n-f"]}</span></span></div>
<div class="nt-card gd"><p class="micro"><span class="key nt-key-g"></span>Gradient descent</p><b><span data-out="g-steps">${r["g-steps"]}</span> <span data-out="g-word">${r["g-word"]}</span></b><span>to f = <span data-out="g-f">${r["g-f"]}</span></span></div>
<div class="nt-hess"><p class="micro">Hessian at Newton's first step</p><div class="mat" data-out="hessian">${r.hessian}</div><p class="nt-note">From <code>tensor_functional_hessian</code>: a backward pass through a backward pass.</p></div>
</div>
</div>`,
    note: `Gradient descent takes ${fmt(GD_STEPS)} steps at most, at the largest fixed step size that stays stable on each surface. Every number here, the contours included, is computed by the engine in this tab.`,
  });
}

function render(o: LabInput) {
  return [
    chapterOpen(chapter),
    section({
      id: "digits",
      eyebrow: "Real handwriting",
      title: "Teach it to read, *in a second*.",
      kicker: `${fmt(o.trainCount)} handwritten digits from 30 people. Train a network on them here, then test it on ${fmt(o.test.y.length)} digits from 13 people it has never seen, or on your own.`,
      body: digitsFigure(o),
    }),
    section({
      id: "weights",
      eyebrow: "Interop",
      title: "Take it to *PyTorch*.",
      kicker: "The trained network leaves the browser as a safetensors file with PyTorch's own parameter names, and as an ONNX graph. PyTorch reads every test digit exactly as FrankenTorch does.",
      body: weightsFigure(o),
    }),
    section({
      id: "filter",
      eyebrow: "Convolution and backprop",
      title: "Learn a filter *from its output*.",
      kicker: `Run a picture through a classic 3 × 3 kernel, then hand FrankenTorch only the before and after. Gradients through \`conv2d\` find the nine weights again, to ${decimals(o.filter)} decimal places.`,
      body: filterFigure(o),
    }),
    section({
      id: "newton",
      eyebrow: "Higher-order autograd",
      title: "Second derivatives, *exactly*.",
      kicker: "Newton's method steps with the Hessian, the matrix of second derivatives. FrankenTorch computes it exactly with a double backward pass, then solves for the step.",
      body: newtonFigure(o),
    }),
    section({
      id: "race",
      eyebrow: "Every optimizer",
      title: "Fifteen optimizers, *one race*.",
      kicker: "SGD to Muon, Adam to LBFGS: every optimizer in ft-optim starts from the same point on the same surface, and the board keeps score. Tap anywhere and the engine races all fifteen from there, in this tab.",
      body: raceFigure(o),
    }),
    chapterClose,
  ].join("\n");
}

export const lab = { chapter, render };
