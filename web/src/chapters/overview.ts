/**
 * The overview between the numbers and the first chapter: what each chapter shows, as six cards with a
 * small drawing each, and the fourteen crates as a stack you can point at.
 */
import { POOL, POW, REM, show } from "../casebook";
import * as facts from "../facts";
import { escape, repo } from "../layout";
import { pct } from "../labs";
import { figure, icon, section, sized } from "../parts";
import { cratesStamp } from "../stamp";
import type { LabInput } from "./lab";
import { ROWS } from "./speed";

/* ---------- Six cards, one per chapter ---------- */

const mono = `font-family="JetBrains Mono, ui-monospace, monospace"`;

/** PyTorch on the left, FrankenTorch on the right, one line lit in both. */
const drawApi = `<svg viewBox="0 0 240 132" aria-hidden="true">
<rect x="6" y="10" width="108" height="112" rx="10" class="pane py"/><rect x="126" y="10" width="108" height="112" rx="10" class="pane rs"/>
<rect x="6" y="52" width="108" height="20" class="lit"/><rect x="126" y="52" width="108" height="20" class="lit"/>
<path d="M114 62 C 120 62 120 62 126 62" class="link"/>
<g ${mono} font-size="7.2" class="code"><text x="14" y="30">import torch</text><text x="14" y="46">l1 = nn.Linear(</text><text x="14" y="66" class="hot">  2, 8)</text><text x="14" y="86">h = l1(x)</text><text x="14" y="104">loss.backward()</text>
<text x="133" y="30">use ft_nn::Linear;</text><text x="133" y="46">let l1 = Linear::new(</text><text x="133" y="66" class="hot">  &amp;mut s, 2, 8, true)?;</text><text x="133" y="86">l1.forward(&amp;mut s, x)?</text><text x="133" y="104">s.tensor_backward(l)?</text></g>
</svg>`;

/** The tape, walked from the loss back to the inputs, each node numbered in the order it ran. */
const drawReplay = `<svg viewBox="0 0 240 132" aria-hidden="true">
<g class="wire"><path d="M44 66H74"/><path d="M106 66H136"/><path d="M168 66H198"/><path d="M90 50 V30 H150 V50"/></g>
<g class="back"><path d="M196 74H170"/><path d="M134 74H108"/><path d="M72 74H46"/></g>
<g class="nodes"><circle cx="28" cy="66" r="16"/><circle cx="90" cy="66" r="16"/><circle cx="152" cy="66" r="16"/><circle cx="214" cy="66" r="16" class="root"/></g>
<g ${mono} font-size="8" text-anchor="middle" class="nm"><text x="28" y="69">x·W</text><text x="90" y="69">relu</text><text x="152" y="69">mse</text><text x="214" y="69">loss</text></g>
<g ${mono} font-size="8" text-anchor="middle" class="ord"><text x="214" y="104">1</text><text x="152" y="104">2</text><text x="90" y="104">3</text><text x="28" y="104">4</text></g>
<text x="120" y="124" ${mono} font-size="7.5" text-anchor="middle" class="cap">backward steps, in the order they ran</text>
</svg>`;

/** Three cases from the casebook: PyTorch's answer beside the engine's. */
const drawParity = (() => {
  // Rows from the casebook; the build's check fails if the engine's column ever disagrees with PyTorch's.
  const rows: [string, number][] = [
    [`pow(${show(POW.base[0]!)}, ${POW.exp[0]})`, POW.torch[0]!],
    [`${show(REM.a[1]!)} % ${show(REM.b[1]!)}`, REM.torch[1]!],
    [`max(${show(POOL.x[2]!)}, ${show(POOL.x[3]!)})`, POOL.torch[1]!],
  ];
  const line = ([op, v]: [string, number], i: number) => {
    const y = 48 + i * 26;
    return `<text x="12" y="${y}" class="op">${escape(op)}</text><text x="150" y="${y}" text-anchor="end">${show(v)}</text><text x="222" y="${y}" text-anchor="end" class="ft">${show(v)} ✓</text>`;
  };
  return `<svg viewBox="0 0 240 132" aria-hidden="true"><g ${mono} font-size="8.5" class="tbl">
<text x="12" y="20" class="hd">case</text><text x="150" y="20" text-anchor="end" class="hd">PyTorch</text><text x="222" y="20" text-anchor="end" class="hd">FrankenTorch</text>
<path d="M8 28H232" class="rule"/>${rows.map(line).join("")}</g></svg>`;
})();

/** A saved tensor bumped from version 0 to 1, and the backward pass that refuses it. */
const drawGuards = `<svg viewBox="0 0 240 132" aria-hidden="true">
<rect x="10" y="22" width="62" height="34" rx="8" class="t"/><rect x="168" y="22" width="62" height="34" rx="8" class="t bad"/>
<path d="M76 39H162" class="arrow"/><path d="M156 34l6 5-6 5" class="arrow"/>
<g ${mono} font-size="9" text-anchor="middle"><text x="41" y="37">b</text><text x="41" y="49" class="v">version 0</text><text x="199" y="37">b</text><text x="199" y="49" class="v">version 1</text><text x="119" y="32" class="mut">b.mul_(2)</text></g>
<rect x="44" y="80" width="152" height="30" rx="15" class="stop"/>
<g ${mono} font-size="8.5" text-anchor="middle"><text x="120" y="99" class="stopt">✕ backward refused</text></g>
</svg>`;

/**
 * The wins in miniature: one bar per op, its length the speedup over PyTorch on a scale to 3×. The rows sit
 * in the middle of the drawing however many there are, and each track ends short of the figure beside it.
 */
const drawSpeed = (() => {
  // A row runs from its name's cap height (y − 9) to the foot of its bar (y + 13).
  const gap = Math.min(40, 110 / ROWS.length);
  const top = 66 - ((ROWS.length - 1) * gap + 4) / 2;
  const bars = ROWS.map((r, i) => {
    const y = Math.round(top + i * gap);
    const w = (r.ratio / 3) * 182;
    return `<text x="14" y="${y - 3}" class="op-n">${escape(r.op)}</text><rect x="14" y="${y + 2}" width="182" height="11" rx="3" class="track"/><rect x="14" y="${y + 2}" width="${w.toFixed(1)}" height="11" rx="3" class="fast"/><text x="226" y="${y + 11}" text-anchor="end" class="x">${escape(r.shown)}</text>`;
  }).join("");
  return `<svg viewBox="0 0 240 132" aria-hidden="true"><g ${mono} font-size="8">${bars}</g></svg>`;
})();

/** A real test digit from the lab, the network's answer as bars, and the file it saves. */
function drawLab(lab: LabInput) {
  // The first test digit, as its 8 × 8 counts.
  const px = lab.test.x.slice(0, 64);
  const cells = px
    .map((v, i) => (v ? `<rect x="${14 + (i % 8) * 11}" y="${16 + Math.floor(i / 8) * 11}" width="10" height="10" rx="1.5" fill-opacity="${(0.15 + (v / 16) * 0.85).toFixed(2)}" class="ink"/>` : ""))
    .join("");
  // The recorded network's real probabilities for that digit, from the engine at build time. The bars' class
  // is not `bar`: the header's `.bar` sets `width: 100%`, which would override every rect's width.
  const bars = lab.sample.probs
    .map(Number)
    .map((p, d) => `<text x="122" y="${(23 + d * 9.6).toFixed(1)}" class="dg">${d}</text><rect x="131" y="${(17 + d * 9.6).toFixed(1)}" width="${Math.max(1.5, p * 92).toFixed(1)}" height="5.5" rx="2.5" class="${d === lab.sample.top ? "prob on" : "prob"}"/>`)
    .join("");
  return `<svg viewBox="0 0 240 132" aria-hidden="true"><rect x="8" y="10" width="100" height="100" rx="8" class="pane"/>${cells}<g ${mono} font-size="7">${bars}</g>
<text x="58" y="124" ${mono} font-size="7.5" text-anchor="middle" class="cap">a real test digit</text><text x="178" y="124" ${mono} font-size="7.5" text-anchor="middle" class="cap">→ .safetensors</text></svg>`;
}

function cards(lab: LabInput) {
  const conf = facts.crateFacts.find((c) => c.dir === "ft-conformance")!;
  const best = Math.max(...ROWS.map((r) => r.ratio));
  const items: { to: string; label: string; colour: string; draw: string; head: string; text: string; stat: string }[] = [
    { to: "api", label: "The API", colour: "#ff8a2b", draw: drawApi, head: "Your PyTorch, in Rust", text: "PyTorch's names and argument order, so a training loop ports line by line.", stat: `${facts.fmt(facts.apiMethods.length)} session methods` },
    { to: "lab", label: "The lab", colour: "#a78bfa", draw: drawLab(lab), head: "Real training, in your tab", text: "Train on real handwriting, learn a filter back, race fifteen optimizers.", stat: `${pct(lab.digits.curve.at(-1)!.test)} on unseen digits` },
    { to: "replay", label: "Replay", colour: "#2fd3b0", draw: drawReplay, head: "Gradients with a receipt", text: "The backward pass runs in a fixed order and reports every step it took.", stat: "Same bits on every run" },
    { to: "parity", label: "Parity", colour: "#ffd166", draw: drawParity, head: "Checked against PyTorch", text: "A harness hands real PyTorch the same case and compares the answers.", stat: `${facts.fmt(conf.tests)} conformance tests` },
    { to: "guards", label: "Guards", colour: "#fb7185", draw: drawGuards, head: "Mistakes stop the run", text: "Change a saved tensor in place and the backward pass refuses, by name.", stat: "No unsafe outside the kernels" },
    { to: "speed", label: "Speed", colour: "#a6e34a", draw: drawSpeed, head: "Faster than PyTorch", text: "Head to head on the same machine and thread count, replicated before it's quoted.", stat: `Up to ${best}× faster` },
  ];
  return `<ul class="glance">${items
    .map(
      (c, i) =>
        `<li class="reveal" style="--chapter:${c.colour};--i:${i}"><a href="#${c.to}"><div class="glance-art">${c.draw}</div><div class="glance-text"><p class="glance-n"><span>${String(i + 1).padStart(2, "0")}</span>${escape(c.label)}</p><h3>${escape(c.head)}</h3><p>${escape(c.text)}</p><p class="glance-stat">${escape(c.stat)}${icon("right")}</p></div></a></li>`,
    )
    .join("")}</ul>`;
}

/* ---------- The stack ---------- */

/** Left to right within a layer, chosen so the wires cross as little as they can. */
const ORDER = ["ft-conformance", "ft-nn", "ft-optim", "ft-data", "ft-api", "ft-autograd", "ft-dispatch", "ft-serialize", "ft-kernel-cpu", "ft-device", "ft-runtime", "ft-core", "ft-kernel-metal", "ft-kernel-cuda"];
const rank = (dir: string) => (ORDER.includes(dir) ? ORDER.indexOf(dir) : ORDER.length);
const POLICY = { forbid: "forbids unsafe", deny: "denies unsafe, with marked exceptions", allow: "unsafe only at the GPU driver boundary" } as const;

function stackFigure() {
  const all = facts.crateFacts;
  const usedBy = (dir: string) => all.filter((c) => c.deps.includes(dir)).map((c) => c.dir);
  // A crate nothing depends on and that depends on nothing stands beside the stack: the GPU crates.
  const apart = all.filter((c) => !c.deps.length && !usedBy(c.dir).length);
  const stacked = all.filter((c) => !apart.includes(c));
  const top = Math.max(...stacked.map((c) => c.layer));
  const policy = (c: facts.Crate) => (c.unsafe === "deny" ? `${POLICY.deny} (${c.allows})` : POLICY[c.unsafe]);
  const node = (c: facts.Crate) => {
    const pub = facts.published[c.package];
    const data = [
      `data-crate="${c.dir}"`,
      `data-uses="${c.uses.join(" ")}"`,
      `data-deps="${c.deps.join(" ")}"`,
      `data-role="${escape(c.role)}"`,
      `data-lines="${facts.fmt(c.lines)}"`,
      `data-tests="${facts.fmt(c.tests)}"`,
      `data-policy="${policy(c)}"`,
      `data-unsafe="${c.unsafe}"`,
      pub ? `data-pub="${pub}"` : "",
    ].join(" ");
    return `<button type="button" class="node u-${c.unsafe}" ${data} aria-pressed="${c.dir === "ft-api"}"><b>${c.dir.replace(/^ft-/, "")}</b><span>${escape(c.role)}</span></button>`;
  };
  const rows = Array.from({ length: top + 1 }, (_, i) => top - i)
    .map((layer) => {
      const here = stacked.filter((c) => c.layer === layer).sort((a, b) => rank(a.dir) - rank(b.dir));
      return `<li class="layer">${here.map(node).join("")}</li>`;
    })
    .join("");
  // The panel for a crate, as figures/stack.ts fills it in when the crate is picked. The panel opens on
  // ft-api; under it the build keeps room for every other crate's (see `sized` in parts.ts), so picking one
  // moves nothing below. Only the panel on show is marked for the script, and only it is a link and a heading.
  // The script lists a crate's users in the order the page shows the crates.
  const inPage = [...Array.from({ length: top + 1 }, (_, i) => stacked.filter((c) => c.layer === top - i).sort((a, b) => rank(a.dir) - rank(b.dir))).flat(), ...apart];
  const detail = (c: facts.Crate, live: boolean) => {
    const out = (name: string) => (live ? ` data-out="${name}"` : "");
    const users = live ? usedBy(c.dir) : inPage.filter((u) => u.deps.includes(c.dir)).map((u) => u.dir);
    const name = live ? `<h3${out("name")}>${c.dir}</h3>` : `<p class="sd-name">${c.dir}</p>`;
    const link = `Open ${c.dir} on GitHub${icon("out")}`;
    return `<p class="micro">Selected</p>${name}<p class="sd-role"${out("role")}>${escape(c.role)}</p>
<dl class="sd-facts"><div><dt>Lines</dt><dd${out("lines")}>${facts.fmt(c.lines)}</dd></div><div><dt>Tests</dt><dd${out("tests")}>${facts.fmt(c.tests)}</dd></div><div class="wide"><dt>Unsafe code</dt><dd${out("policy")}>${policy(c)}</dd></div><div class="wide"><dt>Builds on</dt><dd${out("deps")}>${c.deps.join(", ") || "nothing else in the workspace"}</dd></div><div class="wide"><dt>Used by</dt><dd${out("users")}>${users.join(", ") || "nothing in the workspace"}</dd></div><div class="wide"><dt>crates.io</dt><dd${out("pub")}>${facts.published[c.package] ?? "from git"}</dd></div></dl>
${live ? `<a class="more"${out("link")} href="${repo}/tree/main/crates/${c.dir}">${link}</a>` : `<span class="more">${link}</span>`}`;
  };
  const api = all.find((c) => c.dir === "ft-api")!;
  return figure({
    name: "stack",
    todo: "Point at a crate to see what it stands on",
    kind: "record",
    className: "fig-stack",
    body: `<div class="stack"><div class="stack-map"><svg class="wires" aria-hidden="true"></svg><ol class="layers">${rows}</ol>
<div class="apart"><p class="micro">Beside the stack: GPU crates you call directly</p><div class="layer">${apart.map(node).join("")}</div></div>
<p class="legend"><span class="u-forbid">forbids unsafe</span><span class="u-deny">denies it, with marked exceptions</span><span class="u-allow">GPU driver boundary</span><span class="w-down">builds on</span><span class="w-up">used by</span></p></div>
<aside class="stack-detail" aria-live="polite">${sized({ tag: "div", className: "", first: detail(api, false) }, detail(api, true), all.filter((c) => c !== api).map((c) => detail(c, false)))}</aside></div>`,
    // facts.ts reads the working tree, so a build from edited crates says so.
    note: `Read from each crate's \`Cargo.toml\` and sources at commit \`${facts.head}\`${cratesStamp().includes("+") ? ", plus uncommitted changes" : ""}. A line joins a crate to the ones it depends on directly, unless another of its dependencies already brings that one in.`,
  });
}

function render(lab: LabInput) {
  return [
    section({
      id: "glance",
      eyebrow: "At a glance",
      title: "What's *different here*.",
      kicker: "The rest of this page in six cards. Each one opens its chapter.",
      body: cards(lab),
      level: 2,
    }),
    section({
      id: "stack",
      eyebrow: "Architecture",
      title: `${facts.numberWord(facts.crateFacts.length).replace(/^./, (c) => c.toUpperCase())} crates, *one stack*.`,
      kicker: "Each crate builds only on the ones below it. The session in the middle is what your code calls.",
      body: stackFigure(),
      level: 2,
    }),
  ].join("\n");
}

export const overview = { render };
