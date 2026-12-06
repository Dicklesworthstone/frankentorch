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

function modes() {
  const rows: [string, string, string][] = [
    [
      "An op has no kernel on this path",
      "Refuses with an error.",
      "Falls back to a composite or another backend, and writes `fallback=true` into the evidence ledger.",
    ],
    ["A backward pass starts inside another", "Refused: reentrant depth 0.", "Allowed two levels deep, and flagged in the telemetry."],
    [
      "A checkpoint is decoded",
      "The parser rejects unknown fields.",
      "Fields are checked against an allowlist before parsing. Unknown fields are rejected here too.",
    ],
  ];
  return `<div class="modes reveal" role="table" aria-label="Where strict and hardened mode differ"><div class="mode-row head" role="row"><span role="columnheader">When</span><span role="columnheader">Strict</span><span role="columnheader">Hardened</span></div>${rows
    .map(
      ([when, strict, hard]) =>
        `<div class="mode-row" role="row"><span role="rowheader">${escape(when)}</span><span role="cell"><span class="lbl">Strict</span>${copy(strict)}</span><span role="cell"><span class="lbl">Hardened</span>${copy(hard)}</span></div>`,
    )
    .join("")}</div>
${codebox({ label: "Pick one per session", source: "let strict = FrankenTorchSession::new(ExecutionMode::Strict);\nlet hardened = FrankenTorchSession::new(ExecutionMode::Hardened);", lang: "rust" })}`;
}

/** Why each crate that doesn't forbid unsafe code needs it. facts.ts stops the build if the set changes. */
const WHY: Record<string, (c: facts.Crate) => string> = {
  "ft-kernel-cpu": (c) => `Denies it crate-wide, with ${c.allows} marked exceptions: SIMD intrinsics, output buffers filled without zeroing them first, and parallel writes to disjoint slots.`,
  "ft-kernel-metal": () => "Calls Apple's Metal driver for GPU kernels. Opt-in: nothing in the stack depends on it.",
  "ft-kernel-cuda": () => "Loads the CUDA driver at runtime to find NVIDIA devices and read what they can do. Opt-in: nothing in the stack depends on it.",
};

/** Fourteen crates as a meter: the ones that forbid unsafe code, and a card for each that doesn't. */
function crates() {
  const all = [...facts.crateFacts].sort((a, b) => b.layer - a.layer || a.dir.localeCompare(b.dir));
  const safe = all.filter((c) => c.unsafe === "forbid");
  const rest = all.filter((c) => c.unsafe !== "forbid");
  const shield = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3 5 6v5c0 4.5 3 8 7 10 4-2 7-5.5 7-10V6z"/><path d="m9 12 2 2 4-4"/></svg>`;
  const segs = [...safe, ...rest].map((c) => `<span class="${c.unsafe}"></span>`).join("");
  return `<div class="safety reveal">
<div class="safety-meter"><p><b>${safe.length}</b> of ${all.length} crates forbid unsafe code</p><div class="segs" aria-hidden="true">${segs}</div></div>
<ul class="safe-list">${safe.map((c) => `<li><a href="${repo}/tree/main/crates/${c.dir}">${shield}${escape(c.dir)}</a></li>`).join("")}</ul>
<ul class="unsafe-list">${rest
    .map(
      (c) =>
        `<li class="${c.unsafe}"><a href="${repo}/tree/main/crates/${c.dir}"><p class="micro">${c.unsafe === "deny" ? "deny(unsafe_code), marked exceptions" : "hardware path"}</p><h4>${escape(c.dir)}</h4><p>${escape(WHY[c.dir]!(c))}</p><p class="crate-meta"><span>${facts.fmt(c.lines)} lines</span><span>${facts.fmt(c.tests)} tests</span></p></a></li>`,
    )
    .join("")}</ul></div>`;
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
      kicker: `\`#![forbid(unsafe_code)]\` is checked by the compiler, and nothing inside the crate can switch it off. ${facts.numberWord(facts.forbidCount).replace(/^./, (c) => c.toUpperCase())} of ${facts.numberWord(facts.crateFacts.length)} crates carry it; the rest keep unsafe code to the paths where hardware asks for it.`,
      body: crates(),
    }),
    chapterClose,
  ].join("\n");
}

export const guards = { chapter, render };
