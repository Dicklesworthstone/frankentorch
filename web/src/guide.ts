/** /start/: install, the first programs, a PyTorch-to-FrankenTorch table, and the limits. */
import { INSTALL_CORE, INSTALL_FULL, TIPS } from "./chapters/start";
import { codebox, highlight, output, snippet } from "./code";
import { escape, repo } from "./layout";
import { copy, icon } from "./parts";

const printed = (file: string) => `<div class="printed"><span class="micro">It printed</span><pre tabindex="0">${escape(output(file))}</pre></div>`;

const MAP: [torch: string, ft: string][] = [
  ["torch.tensor(data, requires_grad=True)", "session.tensor_variable(data, shape, true)?"],
  ["torch.zeros(2, 3)", "session.tensor_zeros(vec![2, 3], false)?"],
  ["torch.randn(2, 3)", "session.tensor_randn(vec![2, 3], false)?"],
  ["torch.manual_seed(7)", "session.manual_seed(7)"],
  ["a @ b", "session.tensor_matmul(a, b)?"],
  ["x.relu()", "session.tensor_relu(x)?"],
  ["x.float()", "session.tensor_float(x)?"],
  ["x.tolist()", "session.tensor_values(x)?"],
  ["loss.backward()", "let report = session.tensor_backward(loss)?;"],
  ["w.grad", "session.tensor_gradient(&report, w)"],
  ["with torch.no_grad():", "session.with_no_grad(|s| { … })"],
  ["nn.Linear(2, 8)", "Linear::new(&mut session, 2, 8, true)?"],
  ["model(x)", "model.forward(&mut session, x)?"],
  ["optimizer.step()", "optimizer.step(&mut session, &report)?"],
];

const SECTIONS: [id: string, title: string, body: string][] = [
  [
    "install",
    "Install",
    `<p>${copy("FrankenTorch builds on stable Rust, 1.95 or newer; it needs no Python, no libtorch and no C or C++ compiler. For the whole stack, take every crate from the repository so they all come from one commit, and pin a revision with `rev = \"…\"` once you have one that works for you.")}</p>
${codebox({ label: "Cargo.toml · the whole stack", source: INSTALL_FULL, lang: "toml" })}
<p>${copy("If you only need tensors and autograd, the [crates.io](https://crates.io/crates/frankentorch-api) releases are enough. Don't mix the two: a session from crates.io and a module from the repository are different types to the compiler.")}</p>
${codebox({ label: "Cargo.toml · tensors and autograd only", source: INSTALL_CORE, lang: "toml" })}`,
  ],
  [
    "tensors",
    "A tensor and its gradient",
    `<p>${copy("`TensorContext` gives tensors operators, so the code reads like PyTorch. Every tensor belongs to one session, which holds the values and the autograd tape.")}</p>
${codebox({ label: "examples/autograd.rs", source: snippet("autograd", "autograd"), lang: "rust" })}${printed("autograd")}
<p>${copy("The session API underneath is explicit: each op is a method that takes node ids and returns a `Result`. Everything else on this page uses it.")}</p>`,
  ],
  [
    "train",
    "Train a model",
    `<p>${copy("Modules come from `ft_nn`, optimizers and schedulers from `ft_optim`, and batches from `ft_data`. `tensor_backward` returns a report, and the optimizer's `step` takes it.")}</p>
${codebox({ label: "examples/train.rs", source: snippet("train", "train"), lang: "rust" })}${printed("train")}
<p>${copy("The tape lives in the session, so it grows with every op. `truncate_autograd_graph` cuts it back to the length it had before the loop, once a step's gradients have been applied.")}</p>`,
  ],
  [
    "save",
    "Save and load weights",
    `<p>${copy("A module's `state_dict` is a map from names to tensors. `ft_serialize` writes it as safetensors, the format PyTorch's `safetensors` package and the Hugging Face Hub use. Module parameters keep PyTorch's names, `weight` and `bias`.")}</p>
${codebox({ label: "examples/save_load.rs", source: snippet("save_load", "save"), lang: "rust" })}${printed("save_load")}`,
  ],
  [
    "report",
    "Read the backward report",
    `<p>${copy("`tensor_backward` returns every step it took, the rule it applied at each, the order, and the queue counts. `session.evidence()` keeps a ledger of every op the session dispatched and every backward pass it ran.")}</p>
${codebox({ label: "examples/evidence.rs", source: snippet("evidence", "evidence"), lang: "rust" })}${printed("evidence")}`,
  ],
  [
    "modes",
    "Strict or hardened",
    `<p>${copy("A session runs in one of two modes. Both compute the same numbers. Strict refuses when an op has no kernel on its normal path; hardened falls back to a composite or another backend and records `fallback=true` in the ledger. Hardened also allows a backward pass to start inside another, two levels deep. Start with strict.")}</p>
${codebox({ label: "Choosing the mode", source: "use ft_api::FrankenTorchSession;\nuse ft_core::ExecutionMode;\n\nlet mut session = FrankenTorchSession::new(ExecutionMode::Strict);", lang: "rust" })}
<p>${copy("An in-place write to a tensor that autograd saved is refused in both modes:")}</p>
${codebox({ label: "examples/inplace.rs", source: snippet("inplace", "inplace"), lang: "rust" })}${printed("inplace")}`,
  ],
  [
    "from-pytorch",
    "Coming from PyTorch",
    `<p>${copy("The usual calls, side by side. Names on the right are methods on `FrankenTorchSession` unless they belong to a module or an optimizer.")}</p>
<div class="map" role="table" aria-label="PyTorch calls and their FrankenTorch counterparts"><div class="map-row head" role="row"><span role="columnheader">PyTorch</span><span role="columnheader">FrankenTorch</span></div>${MAP.map(
      ([a, b]) => `<div class="map-row" role="row"><code role="cell">${highlight(a, "python")}</code><code role="cell">${highlight(b, "rust")}</code></div>`,
    ).join("")}</div>`,
  ],
  [
    "tips",
    "Good to know",
    `<ul>${TIPS.map(([h, p]) => `<li><strong>${copy(h)}</strong> ${copy(p)}</li>`).join("")}</ul>
<p class="note">${copy(`The [repository](${repo}) has the rest: every crate, the conformance tests against PyTorch, and the benchmark harness.`)}</p>`,
  ],
];

export const guideNav = SECTIONS.map(([id, t]) => `<li><a href="#${id}">${escape(t)}</a></li>`).join("");

/** The page's route at a glance: five steps, each a link to its section. */
const PATH: [id: string, title: string, what: string][] = [
  ["install", "Install", "A few lines of Cargo.toml, stable Rust 1.95+"],
  ["tensors", "Take a gradient", "Tensors with operators, then `backward`"],
  ["train", "Train a model", "`Linear`, `Adam`, `StepLR`, `DataLoader`"],
  ["save", "Save it", "safetensors, with PyTorch's names"],
  ["report", "Read the report", "Every step, rule and dispatch"],
];

export const guide = `<header class="page-head"><div class="lattice" aria-hidden="true"></div><div class="wrap"><p class="kick"><span class="joint on" aria-hidden="true" style="--chapter:#6cc8f7"></span>Get started</p><h1 class="d2">From <em class="g">Cargo.toml</em> to a trained model.</h1><p class="lede">${copy(
  "Install it, then four complete programs, each shown with what it printed when it ran.",
)}</p>
<ol class="path">${PATH.map(([id, t, what], i) => `<li><a href="#${id}"><span class="path-n">${i + 1}</span><b>${escape(t)}</b><span class="path-what">${copy(what)}</span></a></li>`).join("")}</ol></div></header>
<div class="wrap doc"><nav class="toc" aria-label="On this page"><p class="micro">On this page</p><ol>${guideNav}</ol></nav><article class="prose">${SECTIONS.map(
  ([id, t, body]) => `<section aria-labelledby="${id}"><h2 id="${id}">${escape(t)}</h2>${body}</section>`,
).join("")}
<div class="btnrow guide-end"><a class="btn go" href="${repo}">${icon("star")}Star on GitHub</a><a class="btn" href="/">${icon("left")}Back to the overview</a></div></article></div>`;

export const missing = `<section class="missing"><div class="wrap"><p class="kick"><span class="joint on" aria-hidden="true"></span>404</p><h1 class="d2">No page <em class="g">here</em>.</h1><p class="lede">The address may be mistyped, or the page may have moved.</p><div class="cta"><a class="btn go" href="/">${icon("left")}The overview</a><a class="btn" href="/start/">Get started</a></div></div></section>`;
