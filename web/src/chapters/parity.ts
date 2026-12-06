import { CDIST, DRAWS, POOL, POW, REM, ZERO, addcdivTally, cdistWorst, compare, shortcut, show, type Draws, type Engine } from "../casebook";
import * as facts from "../facts";
import { escape, repo } from "../layout";
import { chapterClose, chapterOpen, copy, figure, footItem, icon, section, type Chapter } from "../parts";

const chapter: Chapter = {
  id: "parity",
  label: "Parity",
  short: "Parity",
  colour: "#ffd166",
  title: "Checked against *PyTorch itself*.",
  thesis:
    "The reference is PyTorch itself. FrankenTorch's conformance harness hands each case to a real PyTorch process and compares the answers bit for bit, down to NaNs, signed zeros and the order of a rounding.",
  sections: [
    ["casebook", "Bit for bit at the edges"],
    ["oracle", "How the check runs"],
  ],
};

const commit = (sha: string) => `<a class="sha" href="${repo}/commit/${sha}">${sha}</a>`;
const cell = (values: number[], against?: number[], live?: string) =>
  `<ol class="vals"${live ? ` data-live="${live}"` : ""}>${(against ? compare(values, against) : values.map((v) => ({ text: show(v), ok: undefined })))
    .map(({ text, ok }) => `<li${ok === undefined ? "" : ` class="${ok ? "ok" : "no"}"`}>${text}</li>`)
    .join("")}</ol>`;
const text = (s: string, cls = "", live?: string) => `<p class="val-text ${cls}"${live ? ` data-live="${live}"` : ""}>${s}</p>`;

export interface CasebookInput {
  engine: Engine;
  draws: Draws;
}

function casebook(o: CasebookInput) {
  const e = o.engine;
  const tally = addcdivTally(o.draws, e.addcdiv);
  const cdist = cdistWorst(e.cdist_diag);
  const rows: { id: string; name: string; did: string; input: string; short: string; torch: string; ft: string; sha: string }[] = [
    {
      id: "pow",
      name: "pow, tensor exponent",
      did: "Naive: `x^e` as `exp(e · ln x)`. `ln` of a negative number is NaN.",
      input: POW.base.map((b, i) => `(${show(b)})<sup>${POW.exp[i]}</sup>`).join("<br>"),
      short: cell(shortcut.pow(), POW.torch),
      torch: cell(POW.torch),
      ft: cell(e.pow, POW.torch, "pow"),
      sha: "bd2696de",
    },
    {
      id: "rem",
      name: "remainder",
      did: "Naive: `a − floor(a / b) · b`. The quotient can round up to a whole number, and the sign of a zero is lost.",
      input: REM.a.map((a, i) => `${show(a)} % ${show(REM.b[i]!)}`).join("<br>"),
      short: cell(shortcut.rem(), REM.torch),
      torch: cell(REM.torch),
      ft: cell(e.remainder, REM.torch, "rem"),
      sha: "bd02f26b",
    },
    {
      id: "acd",
      name: "addcdiv",
      did: "Naive: `input + value · (t1 / t2)`. PyTorch computes `input + (value · t1) / t2`, which rounds differently.",
      input: `${DRAWS} random draws, value ${o.draws.value.toFixed(3)}`,
      short: text(`${tally.oldMatches} of ${DRAWS} match`, tally.oldMatches === DRAWS ? "ok" : "no", "acd-old"),
      torch: text(`${DRAWS} of ${DRAWS} match <code>(value · t1) / t2</code>`),
      ft: text(`${tally.engineMatches} of ${DRAWS} match`, tally.engineMatches === DRAWS ? "ok" : "no", "acd"),
      sha: "72dec3b7",
    },
    {
      id: "pool",
      name: "max_pool1d with NaN",
      did: "Naive: keep the larger value with `if v > m`, starting from −∞. `NaN > m` is false, so a NaN never wins.",
      input: `[${POOL.x.map(show).join(", ")}]<br>kernel 2, stride 2`,
      short: cell(shortcut.pool(), POOL.torch),
      torch: cell(POOL.torch),
      ft: cell(e.maxpool, POOL.torch, "pool"),
      sha: "c891ba2e",
    },
    {
      id: "zero",
      name: "Sign of a zero gradient",
      did: "Naive: start each gradient slot from `0.0 + g`, and `0.0 + (−0.0)` is `+0.0`.",
      input: `d/dx sum(x · −0.0)<br>x = [${ZERO.x.join(", ")}]`,
      short: cell(shortcut.zero(), ZERO.torch),
      torch: cell(ZERO.torch),
      ft: cell(e.zero_grad, ZERO.torch, "zero"),
      sha: "2e0bceac",
    },
    {
      id: "cdist",
      name: "cdist, a point to itself",
      did: "Naive: always `‖a‖² + ‖b‖² − 2a·b`, which cancels badly when two points coincide.",
      input: `cdist(x, x) diagonal<br>${CDIST.rows} × ${CDIST.cols} float32`,
      short: text(`${show(CDIST.before)} <small>measured, largest</small>`, "no"),
      torch: text("0.0 <small>at 25 rows or fewer</small>"),
      ft: text(`${cdist.text} <small>largest of ${CDIST.rows}</small>`, cdist.ok ? "ok" : "no", "cdist"),
      sha: "7eea3021",
    },
  ];
  const body = `<div class="cases" role="table" aria-label="Six edge cases: a naive formula's answer, PyTorch's, and FrankenTorch's">
<div class="case case-head" role="row"><span role="columnheader">Case</span><span role="columnheader">Input</span><span role="columnheader">Naive formula</span><span role="columnheader">PyTorch 2.12</span><span role="columnheader">FrankenTorch</span></div>
${rows
  .map(
    (r) => `<div class="case" role="row" data-case="${r.id}"><div class="case-name" role="rowheader"><h4>${escape(r.name)}</h4><p>${copy(r.did)}</p>${commit(r.sha)}</div>
<div class="case-in" role="cell"><span class="lbl">Input</span><p>${r.input}</p></div><div class="case-v short" role="cell"><span class="lbl">Naive formula</span>${r.short}</div><div class="case-v torch" role="cell"><span class="lbl">PyTorch 2.12</span>${r.torch}</div><div class="case-v ft" role="cell"><span class="lbl">FrankenTorch</span>${r.ft}</div></div>`,
  )
  .join("")}
</div>
<div class="case-run"><button type="button" class="btn sm" data-act="rerun">${icon("redo")}Run it again with new draws</button><p class="case-status" aria-live="polite">Computed by the engine when this site was built. Run it again to recompute them in this tab, with new random draws.</p></div>`;
  return figure({
    name: "casebook",
    todo: "A naive formula, PyTorch, and FrankenTorch on the same inputs",
    kind: "live",
    body,
    foot: `<ul class="fkey">${[
      footItem('<i class="k-torch"></i>', "PyTorch 2.12", "Inputs and answers for pow, remainder, max_pool1d, the zero gradient and cdist, from the conformance record on CPU. addcdiv's column applies PyTorch's order, `(value · t1) / t2`."),
      footItem(icon("check"), "FrankenTorch", "The engine itself. addcdiv and cdist run on random draws; press the button for new ones.", "ok"),
      footItem(icon("cross"), "Naive formula", "Evaluated in JavaScript when the site is built; the naive cdist value is the one the record measured.", "no"),
    ].join("")}</ul>`,
  });
}

/** The check as a flow: one case goes to both engines, and the answers meet at a comparison. */
function oracle() {
  const conf = facts.crateFacts.find((c) => c.dir === "ft-conformance")!;
  const box = (cls: string, ic: string, h: string, p: string, tags: string[]) =>
    `<div class="flow-box ${cls}"><span class="flow-ic" aria-hidden="true">${ic}</span><h4>${escape(h)}</h4><p>${copy(p)}</p><p class="flow-tags">${tags.map((t) => `<span>${copy(t)}</span>`).join("")}</p></div>`;
  const glyph = (d: string) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${d}</svg>`;
  return `<div class="flow reveal" role="list">
<div class="flow-step" role="listitem">${box("f-case", glyph('<rect x="4" y="4" width="16" height="16" rx="3"/><path d="M8 9h8M8 13h8M8 17h5"/>'), "A case", "An op with its inputs, dtype and shape.", [`${facts.fuzzTargets} fuzz targets feed it`])}</div>
<div class="flow-step flow-pair" role="listitem">${box("f-ft", glyph('<path d="M12 3c1 3 6 5 6 11a6 6 0 0 1-12 0c0-3 2-5 3-6 .3 2 1 3 2 3.5C10.5 9 11 6 12 3z"/>'), "FrankenTorch runs it", "Through the session API your code calls.", ["`ft-api`"])}${box("f-pt", glyph('<path d="M8 4h8M9 4v5l-4 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-4-9V4"/>'), "PyTorch runs it", "A live `python3` process, with a timeout.", ["real PyTorch"])}</div>
<div class="flow-step" role="listitem">${box("f-cmp", glyph('<path d="M12 4v16M5 8h14M7 8l-3 7h6zM17 8l-3 7h6z"/>'), "Compared", "Bit for bit where PyTorch is exact, or to a stated tolerance.", ["NaN", "−0.0", "rounding order"])}</div>
<div class="flow-step flow-out" role="listitem"><p class="pass">${icon("check")}Match: the test passes</p><p class="fail">${icon("cross")}Mismatch: it fails, naming the case</p></div>
</div>
<ul class="oracle-facts reveal"><li><b>${facts.fmt(conf.tests)}</b> conformance tests</li><li><b>${facts.fmt(conf.lines)}</b> lines in the conformance crate</li><li><b>${facts.fuzzTargets}</b> fuzz targets feeding it</li><li><b>${facts.fmt(facts.tests)}</b> tests across the workspace</li></ul>`;
}

function render(o: CasebookInput) {
  return [
    chapterOpen(chapter),
    section({
      id: "casebook",
      eyebrow: "Casebook",
      title: "Bit for bit, *even at the edges*.",
      kicker:
        "NaN in a pooling window, a signed zero, a negative base, the order of a rounding: six cases where a naive formula gets the wrong answer and FrankenTorch returns PyTorch's.",
      body: casebook(o),
    }),
    section({
      id: "oracle",
      eyebrow: "The oracle",
      title: "Every case, *against live PyTorch*.",
      kicker: "The conformance crate hands each case to FrankenTorch and to a real PyTorch, then compares what comes back. A mismatch fails the test and names the case.",
      more: ["Read the conformance crate", `${repo}/tree/main/crates/ft-conformance`],
      body: oracle(),
    }),
    chapterClose,
  ].join("\n");
}

export const parity = { chapter, render };
