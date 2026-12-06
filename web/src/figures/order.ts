/** Addition has an order: the same eight partial sums, combined as workers finish or in a fixed tree. */
import { rng } from "../datasets";
import { $, $$, reduced } from "./lib";

const f = Math.fround;
const bits = (v: number) => {
  const d = new DataView(new ArrayBuffer(4));
  d.setFloat32(0, v);
  return d.getUint32(0).toString(16).padStart(8, "0");
};
const shown = (v: number) => v.toPrecision(9).replaceAll("-", "−");

export default function order(root: HTMLElement) {
  const r = rng(4096);
  // Values over six orders of magnitude, so that rounding in the last place depends on the order.
  const values = Array.from({ length: 4096 }, () => f((r() - 0.5) * 10 ** (r() * 6 - 2)));
  const partial = Array.from({ length: 8 }, (_, w) => values.slice(w * 512, w * 512 + 512).reduce((s, v) => f(s + v), 0));
  const tree = (p: number[]): number => (p.length === 1 ? p[0]! : f(tree(p.slice(0, p.length / 2)) + tree(p.slice(p.length / 2))));
  const bars = $$<HTMLElement>(root, ".workers i");
  const labels = $$<HTMLElement>(root, ".workers b");
  const button = $<HTMLButtonElement>(root, '[data-act="run"]');
  const out = (name: string) => $(root, `[data-out="${name}"]`);
  const pick = Math.random;

  const list = (counts: Map<number, number>) =>
    [...counts]
      .sort((a, b) => b[1] - a[1])
      .slice(0, 6)
      .map(([v, n]) => `<li><span class="num">${shown(v)}</span><code>0x${bits(v)}</code><small>${n}×</small></li>`)
      .join("") + (counts.size > 6 ? `<li class="more">and ${counts.size - 6} more</li>` : "");

  button.addEventListener("click", () => {
    const arrive = new Map<number, number>();
    const trees = new Map<number, number>();
    let lastOrder: number[] = [];
    for (let run = 0; run < 200; run++) {
      // Workers finish in a different order each run, as threads do.
      const finish = partial.map((_, i) => i);
      for (let i = finish.length - 1; i > 0; i--) {
        const j = Math.floor(pick() * (i + 1));
        [finish[i], finish[j]] = [finish[j]!, finish[i]!];
      }
      const total = finish.reduce((s, i) => f(s + partial[i]!), 0);
      arrive.set(total, (arrive.get(total) ?? 0) + 1);
      const t = tree(partial);
      trees.set(t, (trees.get(t) ?? 0) + 1);
      lastOrder = finish;
    }
    const results = (n: number) => (n === 1 ? "distinct result" : "distinct results");
    out("arrive-n").textContent = String(arrive.size);
    out("arrive-word").textContent = results(arrive.size);
    out("tree-n").textContent = String(trees.size);
    out("tree-word").textContent = results(trees.size);
    out("arrive").innerHTML = list(arrive);
    out("tree").innerHTML = list(trees);
    root.setAttribute("data-ran", "");
    // The last run's finishing order, drawn as bars that end in that order.
    lastOrder.forEach((w, rank) => {
      labels[w]!.textContent = `${rank + 1}`;
      bars[w]!.style.setProperty("--t", `${0.35 + rank * 0.12}s`);
    });
    if (!reduced) {
      root.classList.remove("go");
      void root.offsetWidth;
      root.classList.add("go");
    }
  });
}
