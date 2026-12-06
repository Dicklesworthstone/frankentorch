/** Runs the two in-place programs in the engine and shows what each returned. */
import { call } from "../client/engine";
import { $, blocked, hold, problem } from "./lib";

interface Result {
  before: { ok: boolean; error?: string; b: number[] };
  after: { ok: boolean; grad?: number[]; b: number[] };
}
const escape = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);

export default function inplace(root: HTMLElement) {
  const button = $<HTMLButtonElement>(root, '[data-act="run"]');
  const before = $(root, '[data-out="before"]');
  const after = $(root, '[data-out="after"]');
  button.addEventListener("click", async () => {
    if (blocked(button)) return;
    hold(button, true);
    root.setAttribute("data-busy", "");
    for (const el of [before, after]) el.classList.remove("fresh");
    try {
      const { result, ms } = await call<Result>({ op: "inplace" });
      $(before, ".verdict-head span").textContent = result.before.ok ? "Allowed" : "Refused";
      $(before, ".verdict-text").innerHTML = `<code>${escape(result.before.error ?? "no error")}</code>`;
      $(after, ".verdict-head span").textContent = result.after.ok ? `Gradient for a: [${(result.after.grad ?? []).join(", ")}]` : "Refused";
      void before.offsetWidth;
      for (const el of [before, after]) el.classList.add("fresh");
      button.innerHTML = button.innerHTML.replace(/Run both in this tab|Ran in [\d.]+ ms; run again/, `Ran in ${ms.toFixed(1)} ms; run again`);
    } catch (error) {
      $(before, ".verdict-text").textContent = problem(error);
    } finally {
      hold(button, false);
      root.removeAttribute("data-busy");
    }
  });
}
