import { codebox } from "../code";
import * as facts from "../facts";
import { escape, repo } from "../layout";
import { chapterClose, chapterOpen, copy, icon, section, type Chapter } from "../parts";

const chapter: Chapter = {
  id: "start",
  label: "Get started",
  short: "Start",
  colour: "#6cc8f7",
  title: "Put it in *your Cargo.toml*.",
  thesis:
    "Add it from GitHub or from crates.io. It builds on stable Rust 1.95 or newer, with no Python, no libtorch and no C++ toolchain.",
  sections: [
    ["install", "Install"],
    ["included", "What you get"],
    ["users", "Who runs it"],
  ],
};

const GIT = repo;
export const INSTALL_FULL = `[dependencies]
ft-api = { package = "frankentorch-api", git = "${GIT}" }
ft-core = { package = "frankentorch-core", git = "${GIT}" }
ft-nn = { git = "${GIT}" }
ft-optim = { git = "${GIT}" }
ft-data = { git = "${GIT}" }
ft-serialize = { git = "${GIT}" }`;
export const INSTALL_CORE = `[dependencies]
ft-api = { package = "frankentorch-api", version = "0.1" }
ft-core = { package = "frankentorch-core", version = "0.1" }
ft-autograd = { package = "frankentorch-autograd", version = "0.1" }`;

/** Practical notes for the guide's last section. */
export const TIPS: [string, string][] = [
  ["Fast on the CPU.", "Sessions run SIMD kernels on the CPU. On Apple hardware, the Metal crate runs GPU kernels for code that calls it directly."],
  ["Float64 unless you ask.", "`tensor_variable` makes f64 tensors. Use `tensor_variable_f32`, or convert with `tensor_float`, `tensor_half` or `tensor_bfloat16`."],
  ["Bring PyTorch weights as safetensors.", "Save them in PyTorch with `safetensors.torch.save_file` and load them with `ft_serialize::load_safetensors`; module parameters keep PyTorch's names."],
  ["Ship to ONNX.", `Sequential models of ${facts.andList(facts.onnxLayers)} layers, with ${facts.onnxActivations.slice(0, -1).join(", ")} or ${facts.onnxActivations.at(-1)} between, export with \`ft_serialize\`.`],
  ["Batches in your own thread.", "`DataLoader` batches, shuffles and samples in the calling thread, with `DistributedSampler` for sharding."],
  ["Pin a revision.", "Put `rev = \"…\"` in Cargo.toml for builds you can reproduce exactly."],
];

/** Projects that ship with FrankenTorch inside, what each one is, and what of FrankenTorch it runs. */
export const USERS: { name: string; href: string; field: string; what: string; runs: string[] }[] = [
  {
    name: "frankensearch",
    href: "https://github.com/Dicklesworthstone/frankensearch",
    field: "Hybrid search",
    what: "Its reranker and embedder run on FrankenTorch 0.1 from crates.io: opt-in in the library, on by default in the fsfs command-line tool.",
    runs: ["BERT cross-encoder", "all-MiniLM-L6-v2"],
  },
  {
    name: "cass",
    href: "https://github.com/Dicklesworthstone/coding_agent_session_search",
    field: "Agent history search",
    what: "Searches coding-agent session history through frankensearch's native path, which replaced its fastembed and ONNX Runtime stack.",
    runs: ["embeddings", "via frankensearch"],
  },
  {
    name: "franken_whisper",
    href: "https://github.com/Dicklesworthstone/franken_whisper",
    field: "Speech recognition",
    what: "Whisper's encoder and decoder on FrankenTorch's CPU kernels, with the Metal crate on macOS.",
    runs: ["Whisper encoder", "decoder", "Metal on macOS"],
  },
  {
    name: "franken_ocr",
    href: "https://github.com/Dicklesworthstone/franken_ocr",
    field: "OCR",
    what: "Reads documents on FrankenTorch kernels, on the CPU alone.",
    runs: ["int8 dynamic linear", "GEMM", "conv2d", "attention", "RMS and layer norm"],
  },
  {
    name: "frankenlife",
    href: "https://github.com/Dicklesworthstone/frankenlife",
    field: "Artificial life",
    what: "A real-time artificial-life lab whose organisms each carry their own neural network.",
    runs: ["typed tensor storage", "CPU reference inference", "Metal compute gateway"],
  },
];

/** The page's closing: who you might be, and where on this page to look first. */
const PATHS: { who: string; what: string; links: [string, string][] }[] = [
  { who: "You port PyTorch code", what: "The same names and argument order, line for line.", links: [["Side by side", "#side-by-side"], ["Look up an op", "#lookup"], ["What's in the box", "#inventory"]] },
  { who: "You ship models", what: "Weights in and out with PyTorch's names, and no Python at run time.", links: [["Take it to PyTorch", "#weights"], ["The stack", "#stack"], ["Install", "#install"]] },
  { who: "You need runs to repeat", what: "A fixed backward order, and a report of every step.", links: [["The tape", "#tape"], ["Addition has an order", "#order"], ["The report", "#ledger"]] },
  { who: "You want proof", what: "Checked against live PyTorch, and timed head to head.", links: [["The casebook", "#casebook"], ["The oracle", "#oracle"], ["Speed", "#wins"]] },
];

/** One way to install: a number, what it brings, the crates it names, and its Cargo.toml. */
const installWay = (n: number, head: string, what: string, crates: string[], box: string) =>
  `<li class="way-in reveal"><div class="way-in-head"><span class="way-n">${n}</span><h4>${escape(head)}</h4><p>${escape(what)}</p><p class="chips">${crates.map((c) => `<code>ft-${c}</code>`).join("")}</p></div>${box}</li>`;

/** What comes in the box, in two columns: training a model, and shipping it. */
function included() {
  const train = [
    "CPU kernels with SIMD; f64, f32, f16 and bf16 tensors",
    "Autograd, first and higher order: `jacobian`, `hessian`, `jvp`, `vjp`",
    `${facts.modules.length} nn modules and ${facts.losses.length} losses`,
    `${facts.optimizers.length} optimizers and ${facts.schedulers.length} learning-rate schedulers`,
    "DataLoader, datasets and samplers",
    "A backward pass in a fixed order, with a report of every step",
  ];
  const ship = [
    "safetensors in and out, with PyTorch's parameter names",
    "State dicts and checkpoints",
    `ONNX export of Sequential models: ${facts.andList(facts.onnxLayers)}, with ${facts.onnxActivations.length} activations`,
    "Apple GPU kernels through the Metal crate",
    "WebAssembly: this page runs it in your browser",
    "Pure Rust: no Python, no libtorch, no C++ toolchain",
  ];
  const col = (head: string, items: string[]) =>
    `<div class="can-col yes"><p class="micro">${head}</p><ul>${items.map((t) => `<li>${icon("check")}<span>${copy(t)}</span></li>`).join("")}</ul></div>`;
  return `<div class="can reveal">${col("To train", train)}${col("To ship", ship)}</div>`;
}

function render() {
  return [
    chapterOpen(chapter),
    section({
      id: "install",
      eyebrow: "Install",
      title: "Two ways *in*.",
      kicker: "Take the whole stack from GitHub, every crate from one commit, or start from the published core on crates.io. Either way it's a few lines of `Cargo.toml`.",
      body: `<ol class="install">${installWay(1, "The whole stack", "From GitHub, every crate at one commit.", ["api", "core", "nn", "optim", "data", "serialize"], codebox({ label: "Cargo.toml · the whole stack", source: INSTALL_FULL, lang: "toml" }))}${installWay(2, "The core", "From crates.io, as versioned releases.", ["api", "core", "autograd"], codebox({ label: "Cargo.toml · from crates.io", source: INSTALL_CORE, lang: "toml" }))}</ol>
<div class="btnrow reveal"><a class="btn go" href="/start/">Read the guide${icon("right")}</a><a class="btn" href="https://crates.io/crates/frankentorch-api">crates.io${icon("out")}</a></div>`,
    }),
    section({
      id: "included",
      eyebrow: "Included",
      title: "Everything a model *needs*.",
      kicker: "From the first tensor to the file you ship, in one stack of Rust crates.",
      body: included(),
    }),
    section({
      id: "users",
      eyebrow: "In use",
      title: "Who *runs it*.",
      kicker: "Search, speech, OCR and artificial life: projects that ship with FrankenTorch inside them today. All of them are open source.",
      body: `<ul class="users">${USERS.map(
        (u) =>
          `<li class="reveal"><a href="${u.href}"><p class="micro">${escape(u.field)}</p><h4>${escape(u.name)}${icon("out")}</h4><p>${escape(u.what)}</p><p class="user-runs">${u.runs.map((r) => `<span>${escape(r)}</span>`).join("")}</p></a></li>`,
      ).join("")}</ul>
<div class="closing reveal"><p class="d3">Read the code, then <em class="g">try it</em>.</p><p class="closing-lede">${copy(`${facts.fmt(facts.apiMethods.length)} session methods, ${facts.fmt(facts.tests)} tests and a live PyTorch oracle, in pure Rust.`)}</p><div class="cta"><a class="btn go" href="/start/">Get started${icon("right")}</a><a class="btn" href="${repo}">${icon("star")}Star on GitHub</a><a class="btn" href="https://crates.io/crates/frankentorch-api">crates.io${icon("out")}</a></div></div>
<ul class="paths">${PATHS.map(
        (p) =>
          `<li class="reveal"><h4>${escape(p.who)}</h4><p>${escape(p.what)}</p><p class="path-links">${p.links.map(([t, h]) => `<a href="${h}">${escape(t)}</a>`).join("")}</p></li>`,
      ).join("")}</ul>`,
    }),
    chapterClose,
  ].join("\n");
}

export const start = { chapter, render };
