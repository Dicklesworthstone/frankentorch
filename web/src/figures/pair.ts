/** Side by side: tabs for the four programs, and lines that light their counterparts. */
import { $$ } from "./lib";

export default function pair(root: HTMLElement) {
  const tabs = $$<HTMLButtonElement>(root, '[role="tab"]');
  const select = (tab: HTMLButtonElement, focus = false) => {
    for (const t of tabs) {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      root.querySelector<HTMLElement>(`#${t.getAttribute("aria-controls")}`)!.hidden = !on;
    }
    if (focus) tab.focus();
  };
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => select(t));
    t.addEventListener("keydown", (e) => {
      const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (e.key === "Home") select(tabs[0]!, true);
      else if (e.key === "End") select(tabs.at(-1)!, true);
      else if (step) select(tabs[(i + step + tabs.length) % tabs.length]!, true);
      else return;
      e.preventDefault();
    });
  });

  // Pointing at (or focusing) a paired line lights it and its twin in the other program.
  let lit: Element[] = [];
  const light = (key: string | null, panel: Element | null) => {
    for (const el of lit) el.classList.remove("hot");
    lit = key && panel ? [...panel.querySelectorAll(`[data-pair="${key}"]`)] : [];
    for (const el of lit) el.classList.add("hot");
  };
  for (const line of $$<HTMLElement>(root, ".line[data-pair]")) {
    // A mouse lights a pair while it hovers; a tap lights it until the next tap, since a lifted finger "leaves" at once.
    line.addEventListener("pointerenter", (e) => {
      if (e.pointerType === "mouse") light(line.dataset.pair!, line.closest(".pair-panel"));
    });
    line.addEventListener("pointerleave", (e) => {
      if (e.pointerType === "mouse") light(null, null);
    });
    line.addEventListener("click", () => light(line.dataset.pair!, line.closest(".pair-panel")));
  }
  // Keyboard: arrow through the lines of a focused block.
  for (const pre of $$<HTMLElement>(root, "pre.code")) {
    const lines = $$<HTMLElement>(pre, ".line[data-pair]");
    if (!lines.length) continue;
    let at = -1;
    pre.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      e.preventDefault();
      at = Math.max(0, Math.min(lines.length - 1, at + (e.key === "ArrowDown" ? 1 : -1)));
      light(lines[at]!.dataset.pair!, pre.closest(".pair-panel"));
    });
    pre.addEventListener("blur", () => {
      at = -1;
      light(null, null);
    });
  }
}
