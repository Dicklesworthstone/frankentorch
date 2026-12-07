/** Addition has an order: the same eight partial sums, combined as workers finish or in a fixed tree. */
import { orderList, orderRuns, orderWord } from "../tape";
import { $, $$, reduced } from "./lib";

export default function order(root: HTMLElement) {
  const bars = $$<HTMLElement>(root, ".workers i");
  const labels = $$<HTMLElement>(root, ".workers b");
  const button = $<HTMLButtonElement>(root, '[data-act="run"]');
  const out = (name: string) => $(root, `[data-out="${name}"]`);

  // The page opens on the build's run; each press makes another, with this tab's own finishing orders.
  button.addEventListener("click", () => {
    const { arrive, tree, last } = orderRuns(Math.random);
    out("arrive-n").textContent = String(arrive.size);
    out("arrive-word").textContent = orderWord(arrive.size);
    out("tree-n").textContent = String(tree.size);
    out("tree-word").textContent = orderWord(tree.size);
    out("arrive").innerHTML = orderList(arrive);
    out("tree").innerHTML = orderList(tree);
    // The last run's finishing order, drawn as bars that end in that order.
    last.forEach((w, rank) => {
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
