import { api } from "./chapters/api";
import { guards, type Inplace } from "./chapters/guards";
import { lab, type LabInput } from "./chapters/lab";
import { overview } from "./chapters/overview";
import { parity, type CasebookInput } from "./chapters/parity";
import { replay } from "./chapters/replay";
import { speed } from "./chapters/speed";
import { start } from "./chapters/start";
import { DATASETS, DEFAULT, OPTIMIZERS, RATES, RUNS, STEPS, percent } from "./datasets";
import { pct } from "./labs";
import * as facts from "./facts";
import { escape, repo } from "./layout";
import { CHAPTER_ORDER, copy, icon, range, seg, sized, type Chapter } from "./parts";

export const chapters: Chapter[] = [api.chapter, lab.chapter, replay.chapter, parity.chapter, guards.chapter, speed.chapter, start.chapter];
if (chapters.map((c) => c.id).join() !== CHAPTER_ORDER.join()) throw Error("home: the chapters are out of CHAPTER_ORDER's order");

export const homeNav = chapters
  .map(
    (c) =>
      `<a href="#${c.id}" data-spy="${c.id}" style="--chapter:${c.colour}"><span class="joint" aria-hidden="true"></span>${escape(c.short)}</a>`,
  )
  .join("");

export interface HomeInput {
  /** The engine's size in bytes, and what the build recorded from it. */
  engineBytes: number;
  first: { fingerprint: string; accuracy: number; loss: string; parameters: number };
  casebook: CasebookInput;
  tape: Record<string, unknown>;
  inplace: Inplace;
  lab: LabInput;
}

/**
 * The hero is the trainer: the decision field fills the right of the screen, live readouts float on it,
 * and a console runs along the bottom. On a phone the three stack: words, field, console.
 */
function hero(o: HomeInput) {
  const mb = (o.engineBytes / 1e6).toFixed(1);
  const rate = RATES.indexOf(DEFAULT.lr);
  const chip = (cls: string, label: string, value: string, tag = "") =>
    `<div class="chip ${cls}"><dt>${label}</dt><dd>${value}${tag}</dd></div>`;
  // The readouts show the recorded run's last frame, which the trainer marks `data-done` (see `show` in
  // figures/trainer.ts); it takes the mark away while a run replays.
  return `<section class="hero" id="fig-trainer" data-fig="trainer" data-mb="${mb}" data-done aria-labelledby="hero-title">
<div class="wrap hero-copy">
<p class="pill"><span class="live-dot" aria-hidden="true"></span><span>PyTorch's API, rebuilt in Rust</span><i aria-hidden="true"></i><span class="wide-only">No Python, no C++</span></p>
<h1 class="d1" id="hero-title"><span>Gradients that</span> <span><em class="g">show their work</em>.</span></h1>
<p class="lede">${copy("Tensors, autograd, `nn`, `optim` and data loading in pure Rust, with PyTorch's names. Every backward pass runs in a fixed order and returns a report of each step, and the numerics are checked against PyTorch itself.")}</p>
<div class="cta"><a class="btn go" href="/start/">Get started${icon("right")}</a><a class="btn" href="${repo}">${icon("star")}Star on GitHub</a></div>
</div>
<div class="hero-field">
<canvas width="720" height="720" role="img" aria-label="A decision field: the plane is shaded orange where the network predicts the orange class and teal where it predicts the teal class, with the 200 training points on top."></canvas>
<dl class="chips">
${chip("c-step", "Step", `<span data-out="step">${STEPS}</span> / ${STEPS}`)}
${chip("c-loss", "Loss", `<span data-out="loss">${o.first.loss}</span>`)}
${chip("c-acc", "Accuracy", `<span data-out="acc">${percent(o.first.accuracy)}</span>`)}
${chip("c-fp", "Weights fingerprint", `<span data-out="fp">${o.first.fingerprint}</span>`, `<em class="flag" data-out="flag">Recorded</em>`)}
${chip("c-net", "Network", `<span data-out="net">2→${DEFAULT.hidden}→${DEFAULT.hidden}→1 · Adam</span>`)}
</dl>
<noscript><p class="field-quiet">The trainer needs JavaScript. Everything else on this page reads without it.</p></noscript>
</div>
<div class="wrap hero-console">
<div class="console" role="group" aria-labelledby="console-title">
<p class="micro console-title" id="console-title"><span class="live-dot" aria-hidden="true"></span>Train it in this tab</p>
<div class="console-sets">
<div><p class="micro">Data</p>${seg("dataset", "Data", DATASETS, DEFAULT.dataset)}</div>
<div><p class="micro">Optimizer</p>${seg("optimizer", "Optimizer", OPTIMIZERS, DEFAULT.optimizer)}</div>
</div>
<div class="console-dials">${range("hidden", "Hidden width", 4, 32, 4, DEFAULT.hidden, String(DEFAULT.hidden))}${range("lr", "Learning rate", 0, RATES.length - 1, 1, rate, String(DEFAULT.lr))}</div>
<div class="console-run">
<div class="curve" aria-hidden="true"><p class="micro">Loss curve</p><svg viewBox="0 0 300 48" preserveAspectRatio="none"><path class="curve-area" d=""/><path class="curve-line" d=""/><line class="curve-at" x1="0" x2="0" y1="0" y2="48"/></svg></div>
<button type="button" class="btn go sm" data-again>${icon("redo")}Train again</button>
</div>
</div>
${sized({ className: "runs", attrs: 'data-out="runs" aria-live="polite"' }, RUNS.recorded, [
  RUNS.training,
  RUNS.fetching(mb),
  // Runs and times with the most digits a visit sees.
  RUNS.done(88, 8888),
  RUNS.done(88, 8888, { run: 88, same: true, recorded: true }),
  RUNS.done(88, 8888, { run: 88, same: false }),
  RUNS.unloaded,
])}
<p class="hero-note">${copy(`${STEPS} full-batch steps of \`bce_with_logits_loss\` on 200 points, run by the FrankenTorch crates compiled to WebAssembly (${mb} MB) in a Web Worker. The fingerprint hashes every weight's bits.`)}</p>
</div>
</section>`;
}

function stats(o: HomeInput) {
  const test = o.lab.digits.curve.at(-1)!.test;
  const items: [string, string, string, string][] = [
    [facts.fmt(facts.apiMethods.length), "session methods", `${facts.fmt(facts.tensorMethods.length)} of them tensor ops, plus functional, linalg, FFT and special functions`, "#lookup"],
    [String(facts.modules.length), "nn modules", "From Linear and Conv3d to LSTM, Transformer and MultiheadAttention", "#inventory"],
    [pct(test), "on unseen handwriting", "A digit reader trained in this page, in about a second", "#digits"],
    [facts.fmt(facts.tests), "tests", `Plus ${facts.fuzzTargets} fuzz targets and a live PyTorch oracle`, "#oracle"],
    ["0", "unsafe outside the kernels", `forbid(unsafe_code) in all ${facts.forbidCount} other crates, checked by the compiler`, "#unsafe"],
  ];
  return `<section class="stats-band" aria-label="FrankenTorch in numbers"><div class="wrap"><ul class="stats">${items
    .map(([n, label, note, to]) => `<li><a href="${to}"><b>${n}</b><strong>${label}</strong><span>${escape(note)}</span></a></li>`)
    .join("")}</ul></div></section>`;
}

export function home(o: HomeInput) {
  return [hero(o), stats(o), overview.render(o.lab), api.render(o.lab.schedules, o.lab.scheduleRoom), lab.render(o.lab), replay.render(o.tape), parity.render(o.casebook), guards.render(o.inplace), speed.render(), start.render()].join("\n");
}
