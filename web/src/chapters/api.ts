import { codebox, output, pairLines, snippet } from "../code";
import * as facts from "../facts";
import { escape } from "../layout";
import { idle, listOf } from "../lookup";
import { FAMILIES, RACERS, SCHEDULES, SCHEDULE_FIRST, scheduleCall, scheduleCards, schedulePaths, schedulePeak, type ScheduleRun } from "../labs";
import { chapterClose, chapterOpen, copy, figure, icon, range, section, type Chapter } from "../parts";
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
      return `<button type="button" class="tile${f.label === OTHER ? " rest" : ""}${size}" style="${style}" data-family="${escape(f.label)}" aria-pressed="false" title="${escape(label)} methods" aria-label="${escape(label)} methods: list them">${inner}</button>`;
    })
    .join("");
  return `<div class="tmap"><p class="micro">${facts.fmt(facts.apiMethods.length)} session methods by family · press one to list it</p><div class="tmap-box">${tiles}</div></div>`;
}

function lookup() {
  return figure({
    name: "lookup",
    todo: "Find any op, or browse by family",
    kind: "live",
    body: `${treemap()}<div class="look" role="search"><label class="q">${icon("search")}<span class="sr">Search the API</span><input type="search" name="q" placeholder="conv2d, lstm, solve, cross_entropy…" autocomplete="off" spellcheck="false" enterkeyhint="search"></label>
<div class="suggest" role="group" aria-label="Try">${["conv2d", "lstm", "attention", "solve", "cross_entropy", "fft", "adamw", "cosine"].map((s) => `<button type="button" class="tag" data-try="${s}">${s}</button>`).join("")}</div></div>
<p class="look-count" aria-live="polite">${escape(idle(listOf(facts.lookupNames).length))}</p><noscript><p class="look-count">The lookup needs JavaScript.</p></noscript><ul class="look-hits"></ul>`,
    note: `${facts.fmt(facts.apiMethods.length)} session methods, ${facts.modules.length} modules, ${facts.optimizers.length} optimizers and ${facts.schedulers.length} schedulers, read from the source at commit \`${facts.head}\` when this page was built.`,
  });
}

/* ---------- What's in the box ---------- */

/** The layer modules by family, in this order of tests; a module no rule claims lands in "More". */
const MODULE_FAMILIES: [family: string, test: RegExp, examples: string[]][] = [
  ["Activations", /^(CELU|ELU|GELU|GLU|Hardshrink|Hardsigmoid|Hardswish|Hardtanh|LeakyReLU|LogSigmoid|LogSoftmax|Mish|PReLU|ReLU6?|RReLU|SELU|Sigmoid|SiLU|Softmax(2d)?|Softmin|Softplus|Softshrink|Softsign|Tanh|Tanhshrink|Threshold)$/, ["ReLU", "GELU", "SiLU"]],
  ["Pooling", /Pool/, ["MaxPool2d", "AvgPool2d", "AdaptiveAvgPool2d"]],
  ["Padding", /Pad\dd$/, ["ZeroPad2d", "ReflectionPad2d", "CircularPad2d"]],
  ["Convolution", /^(Lazy)?Conv|^(Fold|Unfold)$/, ["Conv2d", "Conv3d", "ConvTranspose2d"]],
  ["Resampling and shape", /^(Upsampl|Pixel(Un)?[Ss]huffle|ChannelShuffle|Flatten|Unflatten)/, ["Upsample", "PixelShuffle", "Flatten"]],
  ["Normalization", /Norm/, ["BatchNorm2d", "LayerNorm", "RMSNorm"]],
  ["Linear and embedding", /^((Lazy|Quantized|Bi)?[Ll]inear|Identity|Embedding(Bag)?)$/, ["Linear", "Embedding", "EmbeddingBag"]],
  ["Attention and transformers", /^(MultiheadAttention|Transformer)/, ["MultiheadAttention", "Transformer", "TransformerEncoderLayer"]],
  ["Dropout", /Dropout/, ["Dropout", "Dropout2d", "AlphaDropout"]],
  ["Containers", /^(Sequential|Module(List|Dict)|Parameter(List|Dict))$/, ["Sequential", "ModuleList", "ModuleDict"]],
  ["Recurrent", /^(RNN|LSTM|GRU)(Cell)?$/, ["LSTM", "GRU", "RNN"]],
  ["Distances", /^(CosineSimilarity|PairwiseDistance)$/, ["CosineSimilarity", "PairwiseDistance"]],
];

/** Sort names into the first group whose rule claims them; the rest go last, under "More". */
function grouped(names: string[], rules: [string, RegExp, ...unknown[]][]) {
  const groups = rules.map(([label, test]) => ({ label, names: names.filter((n) => test.test(n)) }));
  const claimed = (n: string) => rules.some(([, test]) => test.test(n));
  // A name two rules claim belongs to the first.
  for (const [i, g] of groups.entries()) g.names = g.names.filter((n) => !rules.slice(0, i).some(([, test]) => test.test(n)));
  const rest = names.filter((n) => !claimed(n));
  return [...groups, { label: "More", names: rest }].filter((g) => g.names.length);
}

/** The layer modules as one row per family: a cell for each module, so a row's length is its count. */
function moduleSpectrum(layers: string[]) {
  const fams = grouped(layers, MODULE_FAMILIES).sort((a, b) => b.names.length - a.names.length);
  const examples = (label: string) => MODULE_FAMILIES.find(([f]) => f === label)?.[2] ?? [];
  const rows = fams
    .map((f) => {
      const shown = examples(f.label).filter((e) => f.names.includes(e)).slice(0, 3);
      const picks = shown.length ? shown : f.names.slice(0, 3);
      const more = f.names.length - picks.length;
      const cells = f.names.map((n) => `<i title="${escape(n)}"></i>`).join("");
      // Screen readers get every name with the family; the squares and the examples are for the eye.
      return `<li><p class="fam-head"><b>${f.names.length}</b><span>${escape(f.label)}</span><span class="sr">: ${escape(f.names.join(", "))}</span></p><span class="cells" aria-hidden="true">${cells}</span><p class="fam-ex" aria-hidden="true">${picks.map((p) => `<code>${escape(p)}</code>`).join("")}${more > 0 ? `<span>+${more}</span>` : ""}</p></li>`;
    })
    .join("");
  // "layers", not "modules": the page counts every nn module elsewhere, and one of those is a loss, listed with the losses.
  return `<li class="inv-card inv-layers reveal"><header class="inv-head"><h4>Layers</h4><p><b>${layers.length}</b> layers in ${fams.length} families · one square each</p></header><ol class="fams" style="--rows:${Math.ceil(fams.length / 2)}">${rows}</ol></li>`;
}

/** A card of names in labelled groups. `tail` is a suffix every name shares, shown faint so the names read faster. */
function groupCard(o: { name: string; count: string; groups: { label: string; names: string[] }[]; tail?: string; chip?: (n: string) => string; after?: string; className?: string }) {
  const chip = o.chip ?? ((n: string) => `<code>${o.tail && n.endsWith(o.tail) ? `${escape(n.slice(0, -o.tail.length))}<span class="sfx">${o.tail}</span>` : escape(n)}</code>`);
  return `<li class="inv-card reveal ${o.className ?? ""}"><header class="inv-head"><h4>${escape(o.name)}</h4><p>${o.count}</p></header><dl class="groups">${o.groups
    .map((g) => `<div><dt>${escape(g.label)}</dt><dd>${g.names.map(chip).join("")}</dd></div>`)
    .join("")}</dl>${o.after ? `<p class="after">${copy(o.after)}</p>` : ""}</li>`;
}

const LOSS_KINDS: [string, RegExp][] = [
  ["Classification", /^(CrossEntropy|NLL|BCE|BCEWithLogits|Focal|MultiMargin|MultiLabelMargin|MultiLabelSoftMargin|SoftMargin|AdaptiveLogSoftmaxWith)Loss$/],
  ["Regression", /^(MSE|L1|SmoothL1|Huber|GaussianNLL|PoissonNLL)Loss$/],
  ["Similarity and ranking", /^(CosineEmbedding|HingeEmbedding|MarginRanking|TripletMargin|TripletMarginWithDistance)Loss$/],
  ["Distributions and sequences", /^(KLDiv|CTC)Loss$/],
];

/** The data pipeline as three stages, top to bottom: what holds the samples, what orders them, what batches them. */
function dataCard() {
  const stage = (n: string, label: string, names: string[], tail?: string) =>
    `<li><p class="micro"><span>${n}</span>${escape(label)}</p><p class="chips">${names.map((x) => `<code>${tail && x.endsWith(tail) && x !== tail ? `${escape(x.slice(0, -tail.length))}<span class="sfx">${tail}</span>` : escape(x)}</code>`).join("")}</p></li>`;
  return `<li class="inv-card inv-data reveal"><header class="inv-head"><h4>Data</h4><p>dataset, sampler, loader</p></header><ol class="pipe">${stage("1", "Datasets", facts.datasets, "Dataset")}${stage("2", "Samplers", facts.samplers, "Sampler")}${stage("3", "Loader", ["DataLoader"])}</ol><p class="after">${copy("`DataLoader` batches and shuffles in the calling thread; `DistributedSampler` shards across workers.")}</p></li>`;
}

/** Dtypes by kind, then the counts of the numeric families beside them. */
function numericsCard() {
  const kinds: [string, RegExp][] = [
    ["Float", /^B?F\d+$/],
    ["Complex", /^Complex/],
    ["Integer", /^I\d+$/],
    ["Quantized", /^QU?Int/],
    ["Logical", /^Bool$/],
  ];
  const stat = (n: number, label: string) => `<div><b>${n}</b><span>${label}</span></div>`;
  return `<li class="inv-card inv-num reveal"><header class="inv-head"><h4>Numerics</h4><p><b>${facts.dtypes.length}</b> dtypes</p></header><dl class="groups">${grouped(facts.dtypes, kinds)
    .map((g) => `<div><dt>${g.label}</dt><dd>${g.names.map((d) => `<code>${escape(d)}</code>`).join("")}</dd></div>`)
    .join("")}</dl><div class="inv-stats">${stat(facts.fftMethods, "FFT")}${stat(facts.linalgMethods, "linalg")}${stat(facts.specialMethods, "special")}</div><p class="chips tail">${["Sparse COO", "Sparse CSR", "autocast", "GradScaler"].map((c) => `<code>${c}</code>`).join("")}</p></li>`;
}

function inventory(run: ScheduleRun) {
  const layers = facts.modules.filter((m) => !facts.losses.includes(m));
  // Each optimizer under its family in the race, with the colour it races in.
  const optimizerGroups = FAMILIES.map(([f, label]) => ({ label, names: RACERS.filter((r) => r.family === f && facts.optimizers.includes(r.name)).map((r) => r.name) }));
  const unraced = facts.optimizers.filter((o) => !RACERS.some((r) => r.name === o));
  if (unraced.length) optimizerGroups.push({ label: "More", names: unraced });
  const optChip = (n: string) => `<code class="dot" style="--c:${RACERS.find((r) => r.name === n)?.colour ?? "var(--faint)"}">${escape(n)}</code>`;
  // Each scheduler with a sparkline of the rate it set, from the same run the live figure below opens on.
  // Drawn about 30 px wide, so every third epoch (and the last) is plenty.
  const schedChip = (n: string) => {
    const s = run.schedules.find((x) => x.name === n);
    const thin = s && { ...s, lrs: s.lrs.filter((_, i) => i % 3 === 0 || i === s.lrs.length - 1), watched: [] };
    const line = thin ? `<svg viewBox="0 0 120 40" preserveAspectRatio="none" aria-hidden="true"><path d="${schedulePaths(thin, run.lr).line}"/></svg>` : "";
    return `<code class="spark">${line}<span>${escape(n.replace(/LR$/, ""))}${n.endsWith("LR") ? '<span class="sfx">LR</span>' : ""}</span></code>`;
  };
  const autograd = [
    { label: "First order", names: ["backward", "grad", "jacobian", "vjp", "jvp", "no_grad"] },
    { label: "Second order", names: ["hessian", "hvp", "vhp"] },
    { label: "Your own", names: ["custom functions"] },
  ];
  const cards = [
    moduleSpectrum(layers),
    groupCard({ name: "Losses", count: `<b>${facts.losses.length}</b> losses`, groups: grouped(facts.losses, LOSS_KINDS), tail: "Loss", className: "inv-wide" }),
    groupCard({ name: "Optimizers", count: `<b>${facts.optimizers.length}</b> optimizers`, groups: optimizerGroups.filter((g) => g.names.length), chip: optChip, after: "Watch all of them [race on real gradients](#race) in the lab." }),
    groupCard({ name: "Schedulers", count: `<b>${facts.schedulers.length}</b> schedulers`, groups: [{ label: `The rate each one sets, over ${run.epochs} epochs`, names: facts.schedulers }], chip: schedChip, after: "Every one [stepped live below](#schedules), with the call that makes it.", className: "inv-sched" }),
    dataCard(),
    groupCard({ name: "Autograd", count: "first and higher order", groups: autograd, after: "Custom functions can define their own double backward." }),
    numericsCard(),
    groupCard({
      name: "Files",
      count: "weights in and out",
      groups: [
        { label: "With PyTorch's parameter names", names: ["safetensors", "state dicts", "checkpoints"] },
        { label: "ONNX export", names: [...facts.onnxLayers, ...facts.onnxActivations] },
      ],
      after: `Sequential models export to ONNX: ${facts.andList(facts.onnxLayers)} layers with ${facts.onnxActivations.slice(0, -1).join(", ")} or ${facts.onnxActivations.at(-1)} between. The lab below hands you both files.`,
    }),
  ];
  return `<ul class="inventory">${cards.join("")}</ul>`;
}

function schedulesFigure(run: ScheduleRun) {
  // The section says "all fifteen schedulers" in words. build.ts checks that the run steps every one in
  // ft-optim; this stops the build if their number changes under the words.
  if (facts.schedulers.length !== 15) throw Error(`api: ft-optim has ${facts.schedulers.length} schedulers; the copy says fifteen`);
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
<div class="sc-detail"><p class="micro">The call, at a period of <span data-out="period">${run.period}</span> epochs · <span data-out="peak">${schedulePeak(first)}</span></p><code data-out="call">${escape(code)}</code><p class="sc-note" data-out="note">${escape(note)}</p></div>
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
      body: inventory(schedules),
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
