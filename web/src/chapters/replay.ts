import { codebox, output, snippet } from "../code";
import { escape } from "../layout";
import { chapterClose, chapterOpen, figure, icon, section, seg, sized, type Chapter } from "../parts";
import { rng } from "../datasets";
import { TAPE_SAY, ledgerCount, orderItems, orderList, orderRuns, orderWord, queueText, type TapeNode, type TapeStep } from "../tape";

const chapter: Chapter = {
  id: "replay",
  label: "Deterministic autograd",
  short: "Replay",
  colour: "#2fd3b0",
  title: "Same graph, *same gradients*.",
  thesis:
    "The backward pass takes ready nodes from a queue ordered by node id, so its order depends on the graph alone, and every call returns a report of its steps. The core `sum` and `mean` reduce over a fixed tree: one thread or many, the same bits.",
  sections: [
    ["tape", "Step through a backward pass"],
    ["order", "Why order matters"],
    ["ledger", "The report in code"],
  ],
};

/** The graph, laid out at build time from the engine's own node list: one column (or row) per depth. */
function graph(tape: Record<string, unknown>, dir: "h" | "v") {
  const nodes = tape.nodes as TapeNode[];
  const depth = new Map<number, number>();
  for (const n of nodes) depth.set(n.id, n.inputs.length ? Math.max(...n.inputs.map((i) => depth.get(i)! + 1)) : 0);
  // Leaves sit one step before the op that first uses them, so the edges stay short.
  for (const n of nodes) {
    if (n.inputs.length) continue;
    const users = nodes.filter((m) => m.inputs.includes(n.id)).map((m) => depth.get(m.id)!);
    if (users.length) depth.set(n.id, Math.min(...users) - 1);
  }
  const levels = Math.max(...depth.values()) + 1;
  const byLevel: TapeNode[][] = Array.from({ length: levels }, () => []);
  for (const n of nodes) byLevel[depth.get(n.id)!]!.push(n);
  const [W, H] = dir === "h" ? [1000, 190] : [340, 640];
  const pos = new Map<number, [number, number]>();
  byLevel.forEach((level, l) => {
    level.forEach((n, r) => {
      const along = dir === "h" ? 56 + (l * (W - 112)) / (levels - 1) : 34 + (l * (H - 68)) / (levels - 1);
      const across = (dir === "h" ? H / 2 + 6 : W / 2) + (r - (level.length - 1) / 2) * (dir === "h" ? 62 : 150);
      pos.set(n.id, dir === "h" ? [along, across] : [across, along]);
    });
  });
  const edges = nodes
    .flatMap((n) =>
      [...new Set(n.inputs)].map((i) => {
        const [x1, y1] = pos.get(i)!;
        const [x2, y2] = pos.get(n.id)!;
        const d =
          dir === "h"
            ? `M${x1.toFixed(1)} ${y1.toFixed(1)}C${((x1 + x2) / 2).toFixed(1)} ${y1.toFixed(1)} ${((x1 + x2) / 2).toFixed(1)} ${y2.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`
            : `M${x1.toFixed(1)} ${y1.toFixed(1)}C${x1.toFixed(1)} ${((y1 + y2) / 2).toFixed(1)} ${x2.toFixed(1)} ${((y1 + y2) / 2).toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`;
        return `<path class="edge" data-from="${i}" data-to="${n.id}" d="${d}"/>`;
      }),
    )
    .join("");
  const kinds: Record<string, string> = { input: "data", target: "data", parameter: "param" };
  const marks = nodes
    .map((n) => {
      const [x, y] = pos.get(n.id)!;
      const kind = kinds[n.op] ?? "op";
      const w = Math.max(44, n.name.length * 9 + 24);
      const id = dir === "h" ? `<text class="id" y="-23">${n.id}</text>` : `<text class="id" x="${-w / 2 - 8}" y="4" text-anchor="end">${n.id}</text>`;
      return `<g class="node ${kind}" data-node="${n.id}" transform="translate(${x.toFixed(1)} ${y.toFixed(1)})"><rect x="${-w / 2}" y="-16" width="${w}" height="32" rx="${kind === "op" ? 8 : 16}"/><text y="5">${escape(n.name)}</text>${id}</g>`;
    })
    .join("");
  return `<svg class="tape-graph ${dir}" viewBox="0 0 ${W} ${H}" role="img" aria-label="The computation graph: x and W1 feed a matmul, then add b1, relu, matmul with W2, add b2, subtract the target y, square, and mean to the loss."><g class="edges">${edges}</g><g class="nodes">${marks}</g></svg>`;
}

function tape(t: Record<string, unknown>) {
  // The page's first run of the tape asks for the same graph in strict mode, the engine's default, and the
  // pass is deterministic, so these are the readouts it will write over them. The ledger's entries are
  // left to the page: the ledger starts closed, so they take no room until someone opens it.
  const order = orderItems(t.nodes as TapeNode[], t.order as number[]);
  const queue = queueText(t.queue as { pushes: number; pops: number; max: number });
  const entries = ledgerCount(t.evidence as unknown[]);
  // Every step the page can show, for the room each line of the step on show keeps.
  const steps = t.steps as TapeStep[];
  const nodes = t.nodes as TapeNode[];
  const grads = t.grads as Record<string, (number | string)[]>;
  return figure({
    name: "tape",
    todo: "Step through the backward pass",
    kind: "live",
    body: `<div class="tape-wrap">${graph(t, "h")}${graph(t, "v")}</div>
<div class="tape-controls"><div class="btnrow"><button type="button" class="btn sm" data-act="step">${icon("step")}Step</button><button type="button" class="btn sm" data-act="play"><span data-when="idle">${icon("play")}Play</span><span data-when="playing">${icon("pause")}Pause</span></button><button type="button" class="btn sm" data-act="reset">${icon("redo")}Reset</button></div>${seg("mode", "Execution mode", [["strict", "Strict"], ["hardened", "Hardened"]], "strict")}</div>
<div class="tape-panels">
<div class="tape-now" aria-live="polite"><p class="micro">Step <span data-out="k">0</span> of <span data-out="n">${steps.length}</span></p>${sized(
    { className: "tape-node", attrs: 'data-out="node"' },
    TAPE_SAY.node,
    steps.map((s) => TAPE_SAY.nodeAt(s, nodes)),
  )}${sized(
    { className: "tape-rule" },
    `<code data-out="rule">${TAPE_SAY.rule}</code>`,
    steps.map((s) => `<code>${escape(s.rule)}</code>`),
  )}${sized({ className: "tape-grad", attrs: 'data-out="grad"' }, "", steps.map((s) => TAPE_SAY.gradAt(s, grads)))}</div>
<div class="tape-side"><p class="micro">Execution order</p><ol class="tape-order" data-out="order">${order}</ol><p class="micro">Queue</p><p class="tape-queue" data-out="queue">${queue}</p><p class="micro">Fingerprint of all parameter gradients</p><p class="tape-fp num" data-out="fp">${escape(String(t.fingerprint))}</p></div>
</div>
<details class="ledger"><summary>The session's evidence ledger <span data-out="ledger-count">${entries}</span></summary><ol data-out="ledger"></ol></details>`,
    note: "One example through a 2 → 3 → 1 ReLU network with a squared-error loss, computed in this tab. Hardened mode leaves every gradient, and the fingerprint, unchanged.",
  });
}

function order() {
  // The page opens on a run the build makes, its finishing orders from a seed. Each list keeps room for the most
  // it can show, six sums and a line for the rest as workers finish and the one sum the fixed tree always
  // gives, so a run in the tab that lands on fewer moves nothing below.
  const run = orderRuns(rng(200));
  const row = `<li><span class="num">−8888.88889</span><code>0x88888888</code><small>200×</small></li>`;
  const vals = (out: string, counts: Map<number, number>, rows: number, more: boolean) =>
    sized({ tag: "ul", className: "order-vals", attrs: `data-out="${out}"` }, orderList(counts), [row.repeat(rows) + (more ? `<li class="more">and 188 more</li>` : "")]);
  const count = (out: string, counts: Map<number, number>, how: string) =>
    `<p class="order-count" aria-live="polite" aria-atomic="true"><b data-out="${out}-n">${counts.size}</b> <span data-out="${out}-word">${orderWord(counts.size)}</span><span class="sr"> ${how}</span></p>`;
  const rank = (w: number) => run.last.indexOf(w) + 1;
  return figure({
    name: "order",
    todo: "Sum the same numbers 200 ways",
    kind: "example",
    body: `<div class="order-top"><p class="order-lede">Eight workers each sum 512 of 4,096 float32 values. The eight partial sums are then added in the order the workers finish, or in a fixed tree.</p><button type="button" class="btn sm" data-act="run">${icon("play")}Run 200 times</button></div>
<div class="workers" aria-hidden="true">${Array.from({ length: 8 }, (_, w) => `<span><i></i><b>${rank(w)}</b></span>`).join("")}</div>
<p class="workers-note">One bar per worker, numbered by where that worker finished in the last of the 200 runs.</p>
<div class="order-cols">
<div class="order-col bad"><p class="micro">As workers finish</p>${count("arrive", run.arrive, "as workers finish")}${vals("arrive", run.arrive, 6, true)}</div>
<div class="order-col good"><p class="micro">In a fixed tree</p>${count("tree", run.tree, "in a fixed tree")}${vals("tree", run.tree, 1, false)}</div>
</div>`,
    note: "Computed with `Math.fround`, which rounds like a float32 add: once when this page was built, and again in this tab each time you press Run. FrankenTorch's core `sum` and `mean` add in the fixed tree.",
  });
}

function render(t: Record<string, unknown>) {
  return [
    chapterOpen(chapter),
    section({
      id: "tape",
      eyebrow: "The tape",
      title: "Step through *a backward pass*.",
      kicker:
        "Walk the backward pass in the order the engine ran it: each node, the rule the report names for it, and the gradient that came out.",
      body: tape(t),
    }),
    section({
      id: "order",
      eyebrow: "Floating point",
      title: "Addition *has an order*.",
      kicker:
        "In floating point, `(a + b) + c` and `a + (b + c)` can differ. Add partial sums as threads finish and the bits change from run to run; add them in a fixed tree and they don't.",
      body: order(),
    }),
    section({
      id: "ledger",
      eyebrow: "In your code",
      title: "The report is *a return value*.",
      kicker:
        "`tensor_backward` returns the steps, the order and the queue counts; `session.evidence()` lists every dispatch, backward pass and change of mode. Here is the whole program, and everything it printed.",
      layout: "split",
      body: `${codebox({ label: "examples/evidence.rs", source: snippet("evidence", "evidence"), lang: "rust" })}<div class="printed reveal"><span class="micro">It printed</span><pre tabindex="0">${escape(output("evidence"))}</pre></div>`,
    }),
    chapterClose,
  ].join("\n");
}

export const replay = { chapter, render };
