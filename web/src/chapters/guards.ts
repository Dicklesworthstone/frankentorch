import { codebox, snippet } from "../code";
import * as facts from "../facts";
import { escape, repo } from "../layout";
import { chapterClose, chapterOpen, copy, figure, icon, section, type Chapter } from "../parts";

const chapter: Chapter = {
  id: "guards",
  label: "Safety",
  short: "Guards",
  colour: "#fb7185",
  title: "A corrupted gradient *stops the run*.",
  thesis:
    "Autograd saves some inputs for the backward pass. Change one in place and the gradient silently goes wrong. FrankenTorch counts versions as PyTorch does, and refuses that backward pass with an error that names the tensor.",
  sections: [
    ["inplace", "Catch an in-place write"],
    ["modes", "Strict and hardened"],
    ["unsafe", "Memory safety"],
  ],
};

export interface Inplace {
  before: { ok: boolean; error?: string; b: number[] };
  after: { ok: boolean; grad?: number[]; b: number[] };
}

function inplace(r: Inplace) {
  const grad = (r.after.grad ?? []).map((g) => String(g)).join(", ");
  return figure({
    name: "inplace",
    todo: "Write to a saved tensor, before and after the backward pass",
    kind: "live",
    body: `<div class="inplace-grid">${codebox({ label: "examples/inplace.rs", source: snippet("inplace", "inplace"), lang: "rust" })}
<div class="verdicts">
<div class="verdict no" data-out="before"><p class="micro">Write, then backward</p><p class="verdict-head">${icon("cross")}<span>Refused</span></p><p class="verdict-text"><code>${escape(r.before.error ?? "")}</code></p></div>
<div class="verdict ok" data-out="after"><p class="micro">Backward, then write</p><p class="verdict-head">${icon("check")}<span>Gradient for a: [${escape(grad)}]</span></p><p class="verdict-text">That is <code>b</code> as it was when <code>c</code> was computed. The write afterwards is safe: b is now [${r.after.b.join(", ")}].</p></div>
<button type="button" class="btn sm" data-act="run">${icon("play")}Run both in this tab</button>
</div></div>`,
    note: "Every in-place op bumps the tensor's version; the backward pass compares it with the version it saved. PyTorch refuses the same program: “one of the variables needed for gradient computation has been modified by an inplace operation”.",
  });
}

/** Where the two modes part: the situation, then what each mode does, side by side. */
function modes() {
  type Way = [ic: Parameters<typeof icon>[0], head: string, rest: string];
  const forks: { when: string; strict: Way; hard: Way }[] = [
    { when: "An op has no kernel on this path", strict: ["cross", "Refuses", "with an error"], hard: ["redo", "Falls back", "to a composite or another backend, and writes `fallback=true` into the evidence ledger"] },
    { when: "A backward pass starts inside another", strict: ["cross", "Refuses", "at reentrant depth 0"], hard: ["check", "Allows two levels", "and flags it in the telemetry"] },
    { when: "A checkpoint is decoded", strict: ["shield", "Rejects unknown fields", "in the parser"], hard: ["shield", "Checks an allowlist first", "then rejects unknown fields too"] },
  ];
  const way = (mode: string, cls: string, [ic, head, rest]: Way) =>
    `<div class="way ${cls}"><p class="micro">${mode}</p><p class="way-head">${icon(ic)}<b>${escape(head)}</b></p><p class="way-rest">${copy(rest)}</p></div>`;
  return `<div class="modes reveal">
<p class="mode-same">${icon("check")}<span>${copy("On the normal path both modes compute the same numbers: the tape above gives one fingerprint in each.")}</span></p>
<ol class="forks">${forks
    .map((f) => `<li><p class="fork-when">${icon("fork")}<span>${escape(f.when)}</span></p><div class="fork-ways">${way("Strict", "strict", f.strict)}${way("Hardened", "hard", f.hard)}</div></li>`)
    .join("")}</ol></div>
${codebox({ label: "Pick one per session", source: "let strict = FrankenTorchSession::new(ExecutionMode::Strict);\nlet hardened = FrankenTorchSession::new(ExecutionMode::Hardened);", lang: "rust" })}`;
}

/** What each kernel crate does, and what it can do. facts.ts stops the build if the set of crates that don't forbid unsafe code changes. */
const KERNELS: Record<string, { where: string; what: (c: facts.Crate) => string; can: (c: facts.Crate) => string[] }> = {
  "ft-kernel-cpu": {
    where: "CPU · SIMD",
    what: (c) => `The CPU kernels, vectorized and run across threads. Unsafe code is denied crate-wide; ${c.allows} marked exceptions cover SIMD intrinsics, output buffers filled without zeroing them first, and parallel writes to disjoint slots.`,
    can: (c) => ["SIMD", "AVX-512 paths", "rayon threads", `${c.allows} marked exceptions`],
  },
  "ft-kernel-metal": {
    where: "Apple GPU · Metal",
    what: () => "Runs transformer encoders on Apple GPUs in one command buffer: matmul, attention, layer norm, GELU and softmax. Its compute gateway runs your own Metal shaders too.",
    can: () => ["opt-in", "f16 weights", "safe API for callers"],
  },
  "ft-kernel-cuda": {
    where: "NVIDIA GPU · CUDA",
    what: () => "Finds NVIDIA GPUs and reads each one's name, memory and compute capability. It loads the driver at runtime, so it builds on any machine without a CUDA toolkit.",
    can: () => ["opt-in", "driver loaded at runtime", "builds anywhere"],
  },
};

/** The crates as two zones: everything that forbids unsafe code, and the kernels at the hardware edge. */
function crates() {
  const all = [...facts.crateFacts].sort((a, b) => b.layer - a.layer || a.dir.localeCompare(b.dir));
  const safe = all.filter((c) => c.unsafe === "forbid");
  const rest = all.filter((c) => c.unsafe !== "forbid");
  const segs = [...safe, ...rest].map((c) => `<span class="${c.unsafe}"></span>`).join("");
  return `<div class="safety reveal">
<div class="zone safe"><div class="zone-head"><p class="micro">${icon("shield")}#![forbid(unsafe_code)]</p><p class="zone-n"><b>${safe.length}</b> crates with no unsafe code</p><p class="zone-sub">Checked by the compiler. Nothing inside a crate can switch it off.</p></div>
<ul class="safe-list">${safe.map((c) => `<li><a href="${repo}/tree/main/crates/${c.dir}">${icon("shield")}${escape(c.dir)}</a></li>`).join("")}</ul></div>
<div class="segs" aria-hidden="true">${segs}</div>
<div class="zone edge"><div class="zone-head"><p class="micro">${icon("chip")}The hardware edge</p><p class="zone-n"><b>${rest.length}</b> kernel crates</p><p class="zone-sub">Where Rust meets SIMD intrinsics and GPU drivers, fenced off from everything above.</p></div>
<ul class="unsafe-list">${rest
    .map((c) => {
      const k = KERNELS[c.dir]!;
      return `<li class="${c.unsafe}"><a href="${repo}/tree/main/crates/${c.dir}"><p class="micro">${escape(k.where)}</p><h4>${escape(c.dir)}</h4><p>${escape(k.what(c))}</p><p class="crate-can">${k.can(c).map((x) => `<span>${escape(x)}</span>`).join("")}</p></a></li>`;
    })
    .join("")}</ul></div></div>`;
}

function render(r: Inplace) {
  return [
    chapterOpen(chapter),
    section({
      id: "inplace",
      eyebrow: "Version counters",
      title: "Catch *an in-place write*.",
      kicker:
        "`c = a · b` saves `b`, because the gradient for `a` is `b`. Double `b` in place before the backward pass and the engine refuses; double it after, and the gradient is right.",
      body: inplace(r),
    }),
    section({
      id: "modes",
      eyebrow: "Two modes",
      title: "Strict and hardened differ *in three places*.",
      kicker:
        "Both compute the same numbers. Off the normal path, strict refuses and hardened carries on where it is safe, recording that it did. For checkpoints, hardened adds a check.",
      layout: "split",
      body: modes(),
    }),
    section({
      id: "unsafe",
      eyebrow: "forbid(unsafe_code)",
      title: "Memory safety, *enforced by the compiler*.",
      kicker: `Every crate above the hardware carries \`#![forbid(unsafe_code)]\`: tensors, autograd, \`nn\`, \`optim\`, data, files and the session your code calls. Unsafe code lives in the ${facts.numberWord(facts.kernelCrates.length)} kernel crates, where Rust meets SIMD intrinsics and GPU drivers.`,
      body: crates(),
    }),
    chapterClose,
  ].join("\n");
}

export const guards = { chapter, render };
