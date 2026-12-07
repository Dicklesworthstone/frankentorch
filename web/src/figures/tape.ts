/** The tape: the engine's own backward report, walked one step at a time over the graph it ran. */
import { call } from "../client/engine";
import { TAPE_SAY, escape, ledgerCount, orderItems, queueText, type TapeNode } from "../tape";
import { $, $$, blocked, hold, problem, reduced, segmented, setHTML, setText, sleep } from "./lib";

interface Tape {
  nodes: TapeNode[];
  values: Record<string, (number | string)[]>;
  grads: Record<string, (number | string)[]>;
  steps: { node: number; rule: string; len: number }[];
  order: number[];
  queue: { pushes: number; pops: number; max: number };
  evidence: { kind: string; summary: string }[];
  fingerprint: string;
}

export default function tape(root: HTMLElement) {
  const out = (name: string) => $(root, `[data-out="${name}"]`);
  const nodes = $$<SVGGElement>(root, "[data-node]");
  const edges = $$<SVGPathElement>(root, ".edge");
  const stepBtn = $<HTMLButtonElement>(root, '[data-act="step"]');
  const playBtn = $<HTMLButtonElement>(root, '[data-act="play"]');
  let data: Tape | undefined;
  let k = 0;
  let mode = "strict";
  // Each press of Play starts a numbered run; Pause, Reset and a newer Play end the older one.
  let playRun = 0;
  const playing = () => playBtn.hasAttribute("data-playing");
  const stop = () => {
    playRun++;
    playBtn.removeAttribute("data-playing");
  };

  function paint() {
    if (!data) return;
    const visited = new Set(data.steps.slice(0, k).map((s) => s.node));
    const now = k ? data.steps[k - 1]!.node : -1;
    for (const g of nodes) {
      const id = Number(g.dataset.node);
      g.classList.toggle("done", visited.has(id) && id !== now);
      g.classList.toggle("now", id === now);
    }
    // Once a node is visited, its gradient flows back along each edge into an input that wants one.
    for (const e of edges) e.classList.toggle("flow", visited.has(Number(e.dataset.to)) && String(e.dataset.from) in data.grads);
    setText(out("k"), String(k));
    setText(out("n"), String(data.steps.length));
    if (!k) {
      setHTML(out("node"), TAPE_SAY.node);
      setText(out("rule"), TAPE_SAY.rule);
      setText(out("grad"), "");
    } else {
      const s = data.steps[k - 1]!;
      out("node").innerHTML = TAPE_SAY.nodeAt(s, data.nodes);
      out("rule").textContent = s.rule;
      out("grad").innerHTML = TAPE_SAY.gradAt(s, data.grads);
    }
    $$<HTMLLIElement>(root, "[data-out=order] li").forEach((li, i) => {
      const id = data!.order[i]!;
      li.classList.toggle("on", id === now);
      li.classList.toggle("done", visited.has(id) && id !== now);
    });
    hold(stepBtn, k >= data.steps.length);
  }

  let ticket = 0;
  async function load() {
    // Switching modes quickly sends several requests; only the newest one's answer is shown.
    const mine = ++ticket;
    root.setAttribute("data-busy", "");
    try {
      const { result } = await call<Tape>({ op: "tape", mode });
      if (mine !== ticket) return;
      data = result;
      setHTML(out("order"), orderItems(data.nodes, data.order));
      setText(out("queue"), queueText(data.queue));
      setText(out("fp"), data.fingerprint);
      out("ledger").innerHTML = data.evidence.map((e) => `<li><b>${escape(e.kind)}</b> ${escape(e.summary)}</li>`).join("");
      setText(out("ledger-count"), ledgerCount(data.evidence));
      paint();
    } catch (error) {
      if (mine === ticket) out("node").textContent = problem(error);
    } finally {
      if (mine === ticket) root.removeAttribute("data-busy");
    }
  }

  stepBtn.addEventListener("click", () => {
    if (blocked(stepBtn)) return;
    if (data && k < data.steps.length) k++;
    paint();
  });
  $(root, '[data-act="reset"]').addEventListener("click", () => {
    stop();
    k = 0;
    paint();
  });
  playBtn.addEventListener("click", async () => {
    if (!data) return;
    if (playing()) return stop();
    if (k >= data.steps.length) k = 0;
    const mine = ++playRun;
    playBtn.setAttribute("data-playing", "");
    while (mine === playRun && data && k < data.steps.length) {
      k++;
      paint();
      await sleep(reduced ? 250 : 650);
    }
    if (mine === playRun) stop();
  });
  segmented(root, "mode", (v) => {
    mode = v;
    void load();
  });
  // The gradient edges animate; they stop while the figure is off screen. One report can carry more than one
  // change, oldest first.
  new IntersectionObserver((entries) => root.toggleAttribute("data-onscreen", entries.at(-1)!.isIntersecting)).observe(root);
  void load();
}
