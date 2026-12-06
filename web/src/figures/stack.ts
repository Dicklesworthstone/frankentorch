/** The stack: wires from each crate to the ones it builds on, and a panel for the crate in hand. */
import { $, $$ } from "./lib";

const SVG = "http://www.w3.org/2000/svg";

export default function stack(root: HTMLElement) {
  const map = $(root, ".stack-map");
  const svg = $<SVGSVGElement>(root, ".wires");
  const nodes = $$<HTMLButtonElement>(root, ".node");
  const byName = new Map(nodes.map((n) => [n.dataset.crate!, n]));
  const words = (s: string | undefined) => (s ? s.split(" ").filter(Boolean) : []);
  const out = (name: string) => $(root, `[data-out="${name}"]`);

  // Everything a crate stands on, however far down.
  const below = (name: string, seen = new Set<string>()): Set<string> => {
    for (const d of words(byName.get(name)?.dataset.deps)) if (!seen.has(d)) below(d, seen.add(d));
    return seen;
  };
  const above = (name: string) => new Set(nodes.filter((n) => below(n.dataset.crate!).has(name)).map((n) => n.dataset.crate!));

  let wires: { from: string; to: string; path: SVGPathElement }[] = [];
  function draw() {
    // Every box is read before the wires change. The wires lie over the map and move nothing, so the boxes
    // are the same either way, but a read after a change makes the browser lay the page out again first.
    const box = map.getBoundingClientRect();
    const rects = new Map(nodes.map((n) => [n, n.getBoundingClientRect()]));
    svg.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
    svg.replaceChildren();
    wires = [];
    for (const n of nodes) {
      const a = rects.get(n)!;
      for (const to of words(n.dataset.uses)) {
        const m = byName.get(to);
        if (!m) continue;
        const b = rects.get(m)!;
        const x1 = a.left + a.width / 2 - box.left;
        const y1 = a.bottom - box.top;
        const x2 = b.left + b.width / 2 - box.left;
        const y2 = b.top - box.top;
        const mid = (y1 + y2) / 2;
        const path = document.createElementNS(SVG, "path");
        path.setAttribute("d", `M${x1.toFixed(1)} ${y1.toFixed(1)}C${x1.toFixed(1)} ${mid.toFixed(1)} ${x2.toFixed(1)} ${mid.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`);
        svg.append(path);
        wires.push({ from: n.dataset.crate!, to, path });
      }
    }
    light(current);
  }

  let current = nodes.find((n) => n.getAttribute("aria-pressed") === "true")?.dataset.crate ?? "ft-api";
  function light(name: string) {
    const down = below(name);
    const up = above(name);
    for (const n of nodes) {
      const c = n.dataset.crate!;
      n.classList.toggle("on", c === name);
      n.classList.toggle("down", down.has(c));
      n.classList.toggle("up", up.has(c));
      n.classList.toggle("dim", c !== name && !down.has(c) && !up.has(c));
    }
    for (const w of wires) {
      const lit = (w.from === name || down.has(w.from)) && (down.has(w.to) || w.to === name);
      const rising = (w.to === name || up.has(w.to)) && up.has(w.from);
      w.path.setAttribute("class", lit ? "down" : rising ? "up" : "");
    }
  }

  function pick(n: HTMLButtonElement) {
    current = n.dataset.crate!;
    for (const o of nodes) o.setAttribute("aria-pressed", String(o === n));
    const d = n.dataset;
    out("name").textContent = current;
    out("role").textContent = d.role ?? "";
    out("lines").textContent = d.lines ?? "";
    out("tests").textContent = d.tests ?? "";
    out("policy").textContent = d.policy ?? "";
    out("deps").textContent = words(d.deps).join(", ") || "nothing else in the workspace";
    out("users").textContent = nodes.filter((o) => words(o.dataset.deps).includes(current)).map((o) => o.dataset.crate).join(", ") || "nothing in the workspace";
    out("pub").textContent = d.pub ?? "from git";
    const link = out("link") as HTMLAnchorElement;
    link.href = link.href.replace(/crates\/[\w-]+$/, `crates/${current}`);
    link.firstChild!.textContent = `Open ${current} on GitHub`;
    light(current);
  }

  for (const n of nodes) {
    n.addEventListener("click", () => pick(n));
    n.addEventListener("pointerenter", (e) => e.pointerType === "mouse" && light(n.dataset.crate!));
    n.addEventListener("pointerleave", (e) => e.pointerType === "mouse" && light(current));
    n.addEventListener("focus", () => pick(n));
  }
  // The observer reports the map's size as soon as it is laid out, before that frame is painted, and the
  // wires are drawn then. Drawing them here as well would measure the page before its layout is done,
  // forcing it, only for the observer's first report to draw every wire again. The crates are lit now.
  new ResizeObserver(draw).observe(map);
  light(current);
}
