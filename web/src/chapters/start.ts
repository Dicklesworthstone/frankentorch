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
    "Tensors and autograd are on crates.io; modules, optimizers and data loading come straight from the repository. It builds on stable Rust 1.95 or newer, with no Python, no libtorch and no C++ toolchain.",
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
  ["Ship to ONNX.", "Linear layers and sequential stacks of them, with ReLU, sigmoid, tanh, GELU or SiLU between, export with `ft_serialize`."],
  ["Batches in your own thread.", "`DataLoader` batches, shuffles and samples in the calling thread, with `DistributedSampler` for sharding."],
  ["Pin a revision.", "The crates move fast. Put `rev = \"…\"` in Cargo.toml for builds you can reproduce."],
];

export const USERS: [name: string, href: string, what: string][] = [
  ["frankensearch", "https://github.com/Dicklesworthstone/frankensearch", "Hybrid search. Its BERT cross-encoder reranker and all-MiniLM-L6-v2 embedder run on FrankenTorch 0.1 from crates.io: opt-in in the library, on by default in the fsfs command-line tool."],
  ["cass", "https://github.com/Dicklesworthstone/coding_agent_session_search", "Searches coding-agent session history through frankensearch's native path, which replaced its fastembed and ONNX Runtime stack."],
  ["franken_whisper", "https://github.com/Dicklesworthstone/franken_whisper", "Speech recognition: Whisper's encoder and decoder on FrankenTorch's CPU kernels, with the Metal crate on macOS."],
  ["franken_ocr", "https://github.com/Dicklesworthstone/franken_ocr", "OCR on FrankenTorch kernels: int8 dynamic linear layers, GEMM, conv2d, attention, RMS and layer norm."],
  ["frankenlife", "https://github.com/Dicklesworthstone/frankenlife", "Typed tensor storage, CPU reference inference and a Metal compute gateway."],
];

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
    "ONNX export of linear stacks",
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
      kicker:
        "For the whole stack, take every crate from the repository, so they all come from one commit. For tensors and autograd alone, the crates.io releases are enough.",
      body: `<div class="install">${codebox({ label: "Cargo.toml · the whole stack", source: INSTALL_FULL, lang: "toml" })}${codebox({ label: "Cargo.toml · tensors and autograd from crates.io", source: INSTALL_CORE, lang: "toml" })}</div>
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
      kicker: "Projects that ship with FrankenTorch inside them today. All of them are open source.",
      body: `<ul class="users">${USERS.map(([name, href, what]) => `<li class="reveal"><a href="${href}"><h4>${escape(name)}${icon("out")}</h4><p>${escape(what)}</p></a></li>`).join("")}</ul>
<div class="closing reveal"><p class="d3">Read the code, then <em class="g">try it</em>.</p><div class="cta"><a class="btn go" href="/start/">Get started${icon("right")}</a><a class="btn" href="${repo}">${icon("star")}Star on GitHub</a></div></div>`,
    }),
    chapterClose,
  ].join("\n");
}

export const start = { chapter, render };
