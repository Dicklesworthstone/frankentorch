import { escape, repo } from "../layout";
import { chapterClose, chapterOpen, copy, figure, footItem, icon, section, type Chapter } from "../parts";

export interface Row {
  op: string;
  /** FrankenTorch's speed over PyTorch's: the conservative bound across certified runs. */
  ratio: number;
  shown: string;
  detail: string;
  /** The loss the backward pass starts from, as the harness forms it. */
  loss: string;
  sha: string;
}

/**
 * Head to head at 8 threads on both sides, from the repository's benchmark record: every row is
 * replicated (two or more certified runs) and quoted at the low end, with the commit that banks it.
 */
export const ROWS: Row[] = [
  { op: "avg_pool1d", ratio: 2.5, shown: "2.5×", detail: "Medians of 2.70× to 2.85× across two certified runs.", loss: "sum()", sha: "25ee311d" },
  { op: "BatchNorm2d, float64", ratio: 1.65, shown: "1.65×", detail: "1.65× and 1.77× in two certified runs, in training mode.", loss: "sum(out²)", sha: "2df652a6" },
];

const best = Math.max(...ROWS.map((r) => r.ratio));

const chapter: Chapter = {
  id: "speed",
  label: "Performance",
  short: "Speed",
  colour: "#a6e34a",
  title: `Up to *${best}× faster* than PyTorch.`,
  thesis:
    "Measured head to head on the same machine at the same thread count, replicated, and quoted at the conservative bound rather than the best run.",
  sections: [
    ["wins", "Where it wins"],
    ["protocol", "How a number is earned"],
  ],
};

function wins() {
  const cards = ROWS.map((r) => {
    // Run time with PyTorch's as 1: two lanes, the shorter one finishing first.
    const t = 1 / r.ratio;
    const lane = (who: string, cls: string, v: number) =>
      `<div class="lane ${cls}"><span>${who}</span><i style="--t:${v.toFixed(3)}"></i><b>${v.toFixed(2)}</b></div>`;
    const race = `<div class="race"><p class="micro">Run time, PyTorch's = 1</p>${lane("PyTorch", "pt", 1)}${lane("FrankenTorch", "ft", t)}</div>`;
    return `<li class="win reveal"><p class="win-op">${escape(r.op)}</p><p class="win-x"><b>≥ ${escape(r.shown)}</b><span>faster than PyTorch</span></p>
${race}<p class="win-detail">${escape(r.detail)}</p><p class="win-tags"><span class="tag-ok">certified</span><span>8 threads each</span><span>loss ${escape(r.loss)}</span><a class="sha" href="${repo}/commit/${r.sha}">${r.sha}</a></p></li>`;
  }).join("");
  return figure({
    name: "wins",
    todo: "FrankenTorch over PyTorch, forward and backward",
    kind: "record",
    body: `<ul class="wins">${cards}</ul>`,
    foot: `<ul class="fkey">${[
      footItem(icon("chip"), "One machine", "AMD Threadripper PRO 5975WX, 32 cores. PyTorch 2.12 on CPU, run in the same invocation.", "tint"),
      footItem(icon("fork"), "Same threads", "8 on each side, for every ratio here.", "tint"),
      footItem(icon("check"), "Certified, then quoted low", "Each run passed its A/A noise controls and its drift gate; ≥ marks the low end across runs.", "tint"),
    ].join("")}</ul>`,
  });
}

function protocol() {
  const glyph = (d: string) =>
    `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
  // Each check, what it does, and the gate it sets.
  const items: [string, string, string, string][] = [
    ['<circle cx="12" cy="13" r="8"/><path d="M12 9v4l2.5 2.5M9 2h6"/>', "Time the op", "Forward and backward only; inputs are built outside the timed region.", "fwd + bwd"],
    ['<rect x="4" y="5" width="6" height="14" rx="1.5"/><rect x="14" y="5" width="6" height="14" rx="1.5"/>', "Sample side by side", "PyTorch runs as a co-process, so each of its samples is taken next to FrankenTorch's.", "interleaved"],
    ['<path d="M3 12c2-4 4-4 6 0s4 4 6 0 4-4 6 0"/>', "Measure the noise", "Each library is timed against itself first; a real difference must clear that spread.", "A/A target 2%"],
    ['<circle cx="12" cy="12" r="8"/><path d="m8.5 12.5 2.5 2.5 4.5-5"/>', "Agree on the answer", "Both sides must produce the same gradient checksum.", "1e-6 relative"],
    ['<path d="M4 17a8 8 0 1 1 16 0"/><path d="M12 17l4-5"/>', "Watch the machine", "Load is sampled around each run, and drift is flagged.", "drift ≤ 1.25×"],
    ['<path d="M9 4 7 20M17 4l-2 16M4 9h16M3 15h16"/>', "Name the binary", "The SHA-256 of the executable that ran sits beside every ratio.", "SHA-256"],
  ];
  return `<ol class="protocol reveal">${items
    .map(([ic, h, p, gate], i) => `<li><span class="p-node">${glyph(ic)}<i>${i + 1}</i></span><h4>${escape(h)}</h4><p>${copy(p)}</p><span class="p-gate">${escape(gate)}</span></li>`)
    .join("")}</ol>
<p class="small-print reveal">${copy("The harness is in the repository: `crates/ft-api/examples/gauntlet_lane_sweep_h2h.rs`.")}</p>`;
}

function render() {
  return [
    chapterOpen(chapter),
    section({
      id: "wins",
      eyebrow: "Head to head",
      title: "Where it *pulls ahead*.",
      kicker: "FrankenTorch's speed over PyTorch's on the same op, forward and backward, at the same thread count.",
      body: wins(),
    }),
    section({
      id: "protocol",
      eyebrow: "Protocol",
      title: "How a number *is earned*.",
      kicker: "Six checks stand behind every ratio on this page, from the head-to-head harness and its quoting rules.",
      body: protocol(),
    }),
    chapterClose,
  ].join("\n");
}

export const speed = { chapter, render };
