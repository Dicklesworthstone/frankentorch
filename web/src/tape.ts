/**
 * The replay chapter's readouts that take room. For the tape: the execution order, the queue counts and the
 * size of the ledger. For the order figure: the sums each way of adding. The build writes them from its own
 * run into the page, and the page writes them again from each run in this tab, with these same functions,
 * so a figure keeps its size when the page's run comes back.
 */
import { rng } from "./datasets";

export const escape = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);

/** One chip per node, in the order the backward pass visited them: its id, then its name. */
export const orderItems = (nodes: { id: number; name: string }[], order: number[]) =>
  order.map((id) => `<li><span class="num">${id}</span> ${escape(nodes.find((n) => n.id === id)?.name ?? String(id))}</li>`).join("");

export const queueText = (q: { pushes: number; pops: number; max: number }) => `${q.pushes} pushes, ${q.pops} pops, at most ${q.max} waiting`;

export const ledgerCount = (evidence: unknown[]) => `(${evidence.length} entries)`;

/**
 * The step on show: the node, the rule the report names for it, and the gradient that came out. The build
 * writes the opening lines and keeps room under each for its longest at any step (`sized` in parts.ts), so
 * stepping through moves nothing below.
 */
export interface TapeStep {
  node: number;
  rule: string;
}
export interface TapeNode {
  id: number;
  name: string;
  op: string;
  inputs: number[];
}
const num = (v: number | string) => (typeof v === "string" ? v : Object.is(v, -0) ? "−0" : Math.abs(v) < 1e-12 ? "0" : String(+v.toPrecision(4)).replaceAll("-", "−"));
const vec = (xs: (number | string)[] | undefined) => (xs ? `[${xs.map(num).join(", ")}]` : "none");
export const TAPE_SAY = {
  node: "Press <b>Step</b> to start at the loss.",
  rule: "The report names a rule for every step.",
  /** Node `s.node`, by name, and what it is. */
  nodeAt: (s: TapeStep, nodes: TapeNode[]) => {
    const node = nodes.find((n) => n.id === s.node)!;
    const kind = node.op === "parameter" ? "a parameter" : node.op === "input" || node.op === "target" ? "an input" : `the ${node.op}`;
    return `Node ${s.node}, <b>${escape(node.name)}</b>: ${escape(kind)}`;
  },
  gradAt: (s: TapeStep, grads: Record<string, (number | string)[]>) => `Gradient: <span class="num">${escape(vec(grads[String(s.node)]))}</span>`,
};

/* ---------- Addition has an order ---------- */
const f = Math.fround;
let partials: number[] | undefined;
/** Eight workers' sums of 512 each of the same 4,096 float32 values, spread over six orders of magnitude so that rounding in the last place depends on the order. */
function partialSums() {
  if (partials) return partials;
  const r = rng(4096);
  const values = Array.from({ length: 4096 }, () => f((r() - 0.5) * 10 ** (r() * 6 - 2)));
  return (partials = Array.from({ length: 8 }, (_, w) => values.slice(w * 512, w * 512 + 512).reduce((s, v) => f(s + v), 0)));
}
const tree = (p: number[]): number => (p.length === 1 ? p[0]! : f(tree(p.slice(0, p.length / 2)) + tree(p.slice(p.length / 2))));

/**
 * The eight partial sums added 200 times in the order the workers finish, shuffled with `pick` as threads
 * finish in a different order each run, and 200 times in a fixed tree. Each map counts the runs that gave
 * each total; `last` is the last run's finishing order, worker by worker. The build makes one such run from
 * a seed, so the figure opens on a result, and each press of Run makes another with this tab's own shuffles.
 */
export function orderRuns(pick: () => number) {
  const partial = partialSums();
  const arrive = new Map<number, number>();
  const fixed = new Map<number, number>();
  let last: number[] = [];
  for (let run = 0; run < 200; run++) {
    const finish = partial.map((_, i) => i);
    for (let i = finish.length - 1; i > 0; i--) {
      const j = Math.floor(pick() * (i + 1));
      [finish[i], finish[j]] = [finish[j]!, finish[i]!];
    }
    const total = finish.reduce((s, i) => f(s + partial[i]!), 0);
    arrive.set(total, (arrive.get(total) ?? 0) + 1);
    const t = tree(partial);
    fixed.set(t, (fixed.get(t) ?? 0) + 1);
    last = finish;
  }
  return { arrive, tree: fixed, last };
}

const bits = (v: number) => {
  const d = new DataView(new ArrayBuffer(4));
  d.setFloat32(0, v);
  return d.getUint32(0).toString(16).padStart(8, "0");
};
/** The six commonest totals, most runs first, then a line for the rest. */
export const orderList = (counts: Map<number, number>) =>
  [...counts]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6)
    .map(([v, n]) => `<li><span class="num">${v.toPrecision(9).replaceAll("-", "−")}</span><code>0x${bits(v)}</code><small>${n}×</small></li>`)
    .join("") + (counts.size > 6 ? `<li class="more">and ${counts.size - 6} more</li>` : "");
export const orderWord = (n: number) => (n === 1 ? "distinct result" : "distinct results");
