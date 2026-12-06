import { escape, repo } from "../layout";
import { chapterClose, chapterOpen, copy, figure, section, type Chapter } from "../parts";

export interface Row {
  op: string;
  /** FrankenTorch's speed over PyTorch's, the conservative bound where there is one. */
  ratio: number;
  shown: string;
  detail: string;
  status: "certified" | "single run";
  sha?: string;
  /** Where the op started, when the record has it: PyTorch's speed over FrankenTorch's before the work. */
  before?: number;
}

/** Head to head at 8 threads on both sides, from the repository's benchmark record. */
export const ROWS: Row[] = [
  { op: "avg_pool1d", ratio: 2.5, shown: "2.5×", detail: "Medians of 2.70× to 2.85× across two certified runs.", status: "certified", sha: "25ee311d", before: 24.92 },
  { op: "conv2d, large shape", ratio: 1.4, shown: "1.40×", detail: "Medians of 1.46× to 1.51×; three runs of three certified.", status: "certified", sha: "0ce06381" },
  { op: "conv3d", ratio: 1.25, shown: "1.25×", detail: "1.45× with FrankenTorch on 16 threads.", status: "single run" },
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
    // Where the op started, when the record has it.
    const story = r.before
      ? `<p class="win-story"><b>${Math.floor(r.before / t)}× faster</b> than before the work on it, which started at ${r.before}× PyTorch's run time.</p>`
      : "";
    return `<li class="win reveal"><p class="win-op">${escape(r.op)}</p><p class="win-x"><b>${r.status === "certified" ? "≥ " : ""}${escape(r.shown)}</b><span>faster than PyTorch</span></p>
${race}${story}<p class="win-detail">${escape(r.detail)}</p><p class="win-tags"><span class="tag-ok">${r.status}</span><span>8 threads each</span>${r.sha ? `<a class="sha" href="${repo}/commit/${r.sha}">${r.sha}</a>` : ""}</p></li>`;
  }).join("");
  return figure({
    name: "wins",
    todo: "FrankenTorch over PyTorch, forward and backward",
    kind: "record",
    body: `<ul class="wins">${cards}</ul>`,
    note: "One machine: an AMD Threadripper PRO 5975WX with 32 cores, PyTorch 2.12 on CPU, 8 threads on both sides. A certified run passed its A/A noise controls and its drift gate, and a ratio marked ≥ is the conservative bound across runs.",
  });
}

function protocol() {
  const glyph = (d: string) =>
    `<span class="p-ic" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${d}</svg></span>`;
  const items: [string, string, string][] = [
    ['<circle cx="12" cy="13" r="8"/><path d="M12 9v4l2.5 2.5M9 2h6"/>', "Time the op, not the setup", "Forward and backward only; inputs are built outside the timed region."],
    ['<rect x="4" y="5" width="6" height="14" rx="1.5"/><rect x="14" y="5" width="6" height="14" rx="1.5"/>', "Sample side by side", "PyTorch runs as a co-process, so each of its samples is taken next to FrankenTorch's."],
    ['<path d="M3 12c2-4 4-4 6 0s4 4 6 0 4-4 6 0"/>', "Measure the noise first", "Each library is timed against itself; a real difference must clear that spread. The target is 2%."],
    ['<circle cx="12" cy="12" r="8"/><path d="m8.5 12.5 2.5 2.5 4.5-5"/>', "Agree on the answer", "Both sides must produce the same gradient checksum, to 1e-6 relative."],
    ['<path d="M4 17a8 8 0 1 1 16 0"/><path d="M12 17l4-5"/>', "Watch the machine", "Load is sampled around each run; a drift above 1.25× is flagged."],
    ['<path d="M9 4 7 20M17 4l-2 16M4 9h16M3 15h16"/>', "Name the binary", "The SHA-256 of the executable that ran sits beside every ratio."],
  ];
  return `<ol class="protocol">${items.map(([ic, h, p]) => `<li class="reveal">${glyph(ic)}<h4>${escape(h)}</h4><p>${copy(p)}</p></li>`).join("")}</ol>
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
      kicker: "Six checks stand behind every ratio, from the head-to-head harness and its quoting rules.",
      layout: "split",
      body: protocol(),
    }),
    chapterClose,
  ].join("\n");
}

export const speed = { chapter, render };
