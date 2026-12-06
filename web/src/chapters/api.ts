import { codebox, output, pairLines, snippet } from "../code";
import * as facts from "../facts";
import { escape } from "../layout";
import { idle, listOf } from "../lookup";
import { SCHEDULES, SCHEDULE_FIRST, rateText, scheduleCall, scheduleCards, type ScheduleRun } from "../labs";
import { chapterClose, chapterOpen, copy, figure, range, section, type Chapter } from "../parts";
import { OTHER, families, squarify, type Tile } from "../treemap";

const chapter: Chapter = {
  id: "api",
  label: "The API",
  short: "API",
  colour: "#ff8a2b",
  title: "Your PyTorch, *in Rust*.",
  thesis:
    "PyTorch's names and argument order, so a training loop moves across line by line. What changes is what Rust asks for: an explicit session, a `?` where a call can fail, and a tape you trim between steps.",
  sections: [
    ["side-by-side", "Side by side"],
    ["lookup", "Look up an op"],
    ["inventory", "What's in the box"],
    ["schedules", "Every schedule, live"],
  ],
};

/** Each tab: the PyTorch program, the compiled Rust example it mirrors, and which lines match. */
const TABS: { id: string; label: string; file: string; part: string; python: string; pairs: [string, string][] }[] = [
  {
    id: "train",
    label: "Training loop",
    file: "train",
    part: "train",
    python: `import torch
from torch import nn
from torch.utils.data import DataLoader

l1 = nn.Linear(2, 8)
l2 = nn.Linear(8, 1)
params = list(l1.parameters())
params += list(l2.parameters())
optimizer = torch.optim.Adam(params, lr=0.01)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 40)

for epoch in range(100):
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    for x, y in loader:
        h = l1(x)
        h = torch.relu(h)
        pred = l2(h)
        loss = nn.functional.mse_loss(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    scheduler.step()`,
    pairs: [
      ["Linear::new(&mut session, 2, 8", "nn.Linear(2, 8)"],
      ["Linear::new(&mut session, 8, 1", "nn.Linear(8, 1)"],
      ["let mut params", "params = list"],
      ["params.extend", "params +="],
      ["Adam::new", "optim.Adam"],
      ["StepLR::new", "StepLR(optimizer"],
      ["for _epoch", "for epoch"],
      ["DataLoader::new", "DataLoader(dataset"],
      ["while let Some(batch)", "for x, y in loader"],
      ["l1.forward", "h = l1(x)"],
      ["tensor_relu", "torch.relu"],
      ["l2.forward", "pred = l2(h)"],
      ["mse_loss", "mse_loss"],
      ["optimizer.zero_grad", "optimizer.zero_grad"],
      ["tensor_backward", "loss.backward"],
      ["optimizer.step", "optimizer.step"],
      ["scheduler.step", "scheduler.step"],
    ],
  },
  {
    id: "autograd",
    label: "Autograd",
    file: "autograd",
    part: "autograd",
    python: `import torch

x = torch.tensor([[1.0, 2.0], [-1.0, 0.5]])
y = torch.tensor([[1.0], [-1.0]])
w1 = torch.tensor([[0.5, -0.25], [0.25, 0.75]], requires_grad=True)
b1 = torch.tensor([[0.1, -0.1]], requires_grad=True)
w2 = torch.tensor([[0.6], [-0.4]], requires_grad=True)

hidden = (x @ w1 + b1).relu()
diff = hidden @ w2 - y
loss = (diff * diff).mean()
loss.backward()

grad_w1 = w1.grad`,
    pairs: [
      ["let x =", "x = torch"],
      ["let y =", "y = torch"],
      ["let w1", "w1 = torch"],
      ["let b1", "b1 = torch"],
      ["let w2", "w2 = torch"],
      ["let hidden", "hidden ="],
      ["let diff", "diff ="],
      ["let loss", "loss ="],
      ["loss.backward", "loss.backward"],
      ["let grad_w1", "grad_w1"],
    ],
  },
  {
    id: "hessian",
    label: "Hessian",
    file: "hessian",
    part: "hessian",
    python: `import torch
from torch.autograd.functional import hessian

b = torch.tensor([1.0, 2.0])

def out(a):
    return torch.linalg.solve(a, b).sum()

a = torch.tensor([[4.0, 1.0], [2.0, 3.0]])
H = hessian(out, a)  # 2 × 2 × 2 × 2`,
    pairs: [
      ["let a =", "a = torch"],
      ["let b =", "b = torch"],
      ["tensor_linalg_solve", "linalg.solve"],
      ["let hessian", "H = hessian"],
    ],
  },
  {
    id: "save",
    label: "Save and load",
    file: "save_load",
    part: "save",
    python: `from torch import nn
from safetensors.torch import save_file, load_file

model = nn.Linear(4, 2)
save_file(model.state_dict(), path)

restored = nn.Linear(4, 2)
weights = load_file(path)
restored.load_state_dict(weights, strict=True)`,
    pairs: [
      ["let model", "model = nn"],
      ["save_safetensors", "save_file"],
      ["let restored", "restored = nn"],
      ["load_safetensors", "load_file"],
      ["restored.load_state_dict", "restored.load_state_dict"],
    ],
  },
];

function pair() {
  const panels = TABS.map((t, i) => {
    const rust = snippet(t.file, t.part);
    const marks = pairLines(rust, t.python, t.pairs);
    return `<div class="pair-panel" id="pair-${t.id}" role="tabpanel" aria-labelledby="pair-tab-${t.id}"${i ? " hidden" : ""}>
<div class="pair-grid">${codebox({ label: "PyTorch", source: t.python, lang: "python", marks: marks.python, className: "py" })}${codebox({ label: `FrankenTorch · examples/${t.file}.rs`, source: rust, lang: "rust", marks: marks.rust, className: "rs" })}</div>
<div class="printed"><span class="micro">It printed</span><pre tabindex="0">${escape(output(t.file))}</pre></div></div>`;
  }).join("");
  const tabs = `<div class="tabs" role="tablist" aria-label="Examples">${TABS.map(
    (t, i) =>
      `<button type="button" role="tab" id="pair-tab-${t.id}" aria-controls="pair-${t.id}" aria-selected="${i === 0}" tabindex="${i ? -1 : 0}">${escape(t.label)}</button>`,
  ).join("")}</div>`;
  return figure({
    name: "pair",
    todo: "Find each line's twin",
    kind: "example",
    body: tabs + panels,
    note: "Each FrankenTorch example is a complete program, compiled and run before the site is built; under it is what it printed.",
  });
}

/** The session's methods by family, as a treemap whose tiles search the lookup below them. */
function treemap() {
  const fams = families(facts.apiMethods);
  // One layout for a wide box and one for a narrow one; each tile carries both and CSS picks.
  const wide = squarify(fams.map((f) => f.n), 100, 42);
  const narrow = squarify(fams.map((f) => f.n), 100, 125);
  const at = (t: Tile[], i: number) => t.find((r) => r.i === i)!;
  const hues = ["#ff8a2b", "#2fd3b0", "#ffd166", "#6cc8f7", "#a6e34a", "#fb7185"];
  const tiles = fams
    .map((f, i) => {
      const a = at(wide, i);
      const b = at(narrow, i);
      const pc = (v: number, of: number) => `${((v / of) * 100).toFixed(3)}%`;
      const style = `--c:${f.label === OTHER ? "#82958b" : hues[i % hues.length]};--x:${pc(a.x, 100)};--y:${pc(a.y, 42)};--w:${pc(a.w, 100)};--h:${pc(a.h, 42)};--nx:${pc(b.x, 100)};--ny:${pc(b.y, 125)};--nw:${pc(b.w, 100)};--nh:${pc(b.h, 125)}`;
      // Small tiles show the count alone; the name is in the tooltip and the accessible label. The narrow
      // layout sizes its tiles differently, so it has its own classes.
      const size = (a.w * a.h < 38 ? " xs" : a.w * a.h < 90 ? " sm" : "") + (b.w < 24 || b.h < 8 ? " nxs" : b.w < 34 || b.h < 12 ? " nsm" : "");
      // The accessible name starts with exactly what the tile shows, then says what pressing it does.
      const label = `${f.label} ${facts.fmt(f.n)}`;
      const inner = `<b>${escape(f.label)}</b> <span>${facts.fmt(f.n)}</span>`;
      return `<button type="button" class="tile${f.label === OTHER ? " rest" : ""}${size}" style="${style}" data-family="${escape(f.label)}" title="${escape(label)} methods" aria-label="${escape(label)} methods: list them">${inner}</button>`;
    })
    .join("");
  return `<div class="tmap"><p class="micro">${facts.fmt(facts.apiMethods.length)} session methods by family · press one to list it</p><div class="tmap-box">${tiles}</div></div>`;
}

function lookup() {
  return figure({
    name: "lookup",
    todo: "Find any op, or browse by family",
    kind: "live",
    body: `${treemap()}<div class="look" role="search"><label class="q"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/></svg><span class="sr">Search the API</span><input type="search" name="q" placeholder="conv2d, lstm, solve, cross_entropy…" autocomplete="off" spellcheck="false" enterkeyhint="search"></label>
<div class="suggest" role="group" aria-label="Try">${["conv2d", "lstm", "attention", "solve", "cross_entropy", "fft", "adamw", "cosine"].map((s) => `<button type="button" class="tag" data-try="${s}">${s}</button>`).join("")}</div></div>
<p class="look-count" aria-live="polite">${escape(idle(listOf(facts.lookupNames).length))}</p><noscript><p class="look-count">The lookup needs JavaScript.</p></noscript><ul class="look-hits"></ul>`,
    note: `${facts.fmt(facts.apiMethods.length)} session methods, ${facts.modules.length} modules, ${facts.optimizers.length} optimizers and ${facts.schedulers.length} schedulers, read from the source at commit \`${facts.head}\`. A name here means the method exists; the [tests](https://github.com/Dicklesworthstone/frankentorch/tree/main/crates/ft-conformance) say how closely it matches PyTorch.`,
  });
}

function inventory() {
  const layers = facts.modules.filter((m) => !facts.losses.includes(m));
  const pick = (names: string[]) => names.filter((n) => layers.includes(n) || facts.optimizers.includes(n));
  const cards: [string, string, string[], string?][] = [
    ["Layers", `${layers.length} modules`, pick(["Linear", "Conv1d", "Conv2d", "Conv3d", "ConvTranspose2d", "LSTM", "GRU", "Transformer", "MultiheadAttention", "Embedding", "EmbeddingBag", "Bilinear", "Upsample", "PixelShuffle", "Fold", "Unfold"]), "And the activations, poolings, paddings, dropouts and containers around them."],
    ["Normalization", "batch, layer, group, RMS", pick(["BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "LayerNorm", "GroupNorm", "InstanceNorm2d", "RMSNorm", "LocalResponseNorm"])],
    ["Losses", `${facts.losses.length} losses`, facts.losses.slice(0, 14), facts.losses.length > 14 ? `Also ${facts.losses.slice(14).join(", ")}.` : undefined],
    ["Optimizers", `${facts.optimizers.length}`, facts.optimizers, "Watch all of them [race on real gradients](#race) in the lab."],
    ["Schedulers", `${facts.schedulers.length}`, facts.schedulers, "Every one [stepped live below](#schedules), with the call that makes it."],
    ["Data", "loading and sampling", ["DataLoader", ...facts.datasets, ...facts.samplers]],
    ["Autograd", "first and higher order", ["backward", "jacobian", "hessian", "jvp", "vjp", "hvp", "no_grad", "custom functions"], "Custom functions can define their own double backward."],
    ["Numerics", `${facts.dtypes.length} dtypes`, facts.dtypes, `Sparse COO and CSR; ${facts.fftMethods} FFT, ${facts.linalgMethods} linalg and ${facts.specialMethods} special-function methods; autocast and GradScaler.`],
    ["Files", "weights in and out", ["safetensors", "state dicts", "checkpoints", "ONNX export"], "Reads and writes safetensors with PyTorch's parameter names, and exports linear stacks to ONNX. The lab below hands you both."],
  ];
  return `<ul class="inventory">${cards
    .map(
      ([name, count, chips, after]) =>
        `<li class="card reveal"><h4>${escape(name)}<small>${escape(count)}</small></h4><p class="chips">${chips.map((c) => `<code>${escape(c)}</code>`).join("")}</p>${after ? `<p class="after">${copy(after)}</p>` : ""}</li>`,
    )
    .join("")}</ul>`;
}

function schedulesFigure(run: ScheduleRun) {
  const first = run.schedules.find((s) => s.name === SCHEDULE_FIRST)!;
  const { code, note } = scheduleCall(first);
  const shown = `${run.period} epochs`;
  return figure({
    name: "schedules",
    todo: "Slide the period and every schedule is stepped again",
    kind: "live",
    className: "fig-schedules",
    body: `<div class="sc-top">${range("period", "Period", SCHEDULES.min, SCHEDULES.max, 1, run.period, shown)}<p class="sc-axis micro">Learning rate, 0 to ${run.lr}, over ${run.epochs} epochs. Faint lines mark each period.</p></div>
<ul class="sc-grid">${scheduleCards(run)}</ul>
<div class="sc-detail"><p class="micro">The call, at a period of <span data-out="period">${run.period}</span> epochs · <span data-out="peak">peak ${rateText(first.peak)}, ends at ${rateText(first.last)}</span></p><code data-out="call">${escape(code)}</code><p class="sc-note" data-out="note">${escape(note)}</p></div>
<p class="sc-status" data-out="status" aria-live="polite">Stepped through ${run.epochs} epochs when this site was built, by the same engine. Press a schedule to see its call.</p>`,
    note: `Each schedule drives \`SGD::new(params, ${run.lr}).momentum(0.9)\` and is read back with \`get_lr\` once an epoch. \`ReduceLROnPlateau\` watches a real loss, dashed: SGD training on the lab's narrow bowl at the rate the scheduler sets, ${SCHEDULES.steps_per_epoch} steps an epoch.`,
  });
}

function render(schedules: ScheduleRun) {
  return [
    chapterOpen(chapter),
    section({
      id: "side-by-side",
      eyebrow: "Side by side",
      title: "The same program, *line for line*.",
      kicker:
        "Four PyTorch programs beside their FrankenTorch twins. Point at or tap a line, or arrow through a block, to light its counterpart.",
      body: pair(),
    }),
    section({
      id: "lookup",
      eyebrow: "Coverage",
      title: "Look up *the op you need*.",
      kicker:
        "Every public name, read from the source when this page was built. PyTorch spellings work: `conv2d` finds `tensor_conv2d`, `functional_conv2d` and `Conv2d`.",
      body: lookup(),
    }),
    section({
      id: "inventory",
      eyebrow: "Inventory",
      title: "What's *in the box*.",
      kicker: "The parts of PyTorch most programs touch, by family. Names are PyTorch's.",
      body: inventory(),
    }),
    section({
      id: "schedules",
      eyebrow: "Learning-rate schedules",
      title: "All fifteen schedulers, *stepped live*.",
      kicker: "Warmups, cosines, restarts, cycles and plateaus, each one ft-optim's own scheduler driving a real optimizer. Change the period and the engine runs all fifteen again.",
      body: schedulesFigure(schedules),
    }),
    chapterClose,
  ].join("\n");
}

export const api = { chapter, render };
