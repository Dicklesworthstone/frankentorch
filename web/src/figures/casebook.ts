/** Recomputes the casebook's live column in this tab, with fresh draws for addcdiv and cdist. */
import { CDIST, DRAWS, POOL, POW, REM, ZERO, addcdivTally, cdistWorst, compare, draws, request, revive } from "../casebook";
import { call } from "../client/engine";
import { $, $$, blocked, hold, problem } from "./lib";

export default function casebook(root: HTMLElement) {
  const button = $<HTMLButtonElement>(root, '[data-act="rerun"]');
  const status = $(root, ".case-status");
  const cells = (name: string, values: number[], torch: number[]) => {
    const el = $(root, `[data-live="${name}"]`);
    el.innerHTML = compare(values, torch).map(({ text, ok }) => `<li class="${ok ? "ok" : "no"}">${text}</li>`).join("");
  };
  const text = (name: string, html: string, ok: boolean) => {
    const el = $(root, `[data-live="${name}"]`);
    el.innerHTML = html;
    el.classList.toggle("ok", ok);
    el.classList.toggle("no", !ok);
  };
  button.addEventListener("click", async () => {
    if (blocked(button)) return;
    hold(button, true);
    root.setAttribute("data-busy", "");
    status.textContent = "Running the six cases in this tab…";
    const d = draws((Math.random() * 2 ** 32) >>> 0);
    try {
      const { result, ms } = await call<Record<string, (number | string)[]>>(request(d));
      const r = (k: string) => revive(result[k]!);
      cells("pow", r("pow"), POW.torch);
      cells("rem", r("remainder"), REM.torch);
      cells("pool", r("maxpool"), POOL.torch);
      cells("zero", r("zero_grad"), ZERO.torch);
      const t = addcdivTally(d, r("addcdiv"));
      text("acd", `${t.engineMatches} of ${DRAWS} match`, t.engineMatches === DRAWS);
      text("acd-old", `${t.oldMatches} of ${DRAWS} match`, t.oldMatches === DRAWS);
      $(root, '[data-case="acd"] .case-in p').textContent = `${DRAWS} random draws, value ${d.value.toFixed(3)}`;
      const worst = cdistWorst(r("cdist_diag"));
      text("cdist", `${worst.text} <small>largest of ${CDIST.rows}</small>`, worst.ok);
      const live = $$(root, ".case-v.ft li.ok, .case-v.ft .val-text.ok").length;
      status.textContent = `Computed in this tab in ${ms.toFixed(1)} ms. The fixed engine agrees with PyTorch in ${live} of ${live + $$(root, ".case-v.ft li.no, .case-v.ft .val-text.no").length} checks; the old addcdiv order matched ${t.oldMatches} of ${DRAWS} new draws.`;
      for (const el of $$(root, ".case-v.ft")) {
        el.classList.remove("fresh");
        void el.offsetWidth;
        el.classList.add("fresh");
      }
    } catch (error) {
      status.textContent = `${problem(error)} Press the button to try again.`;
    } finally {
      hold(button, false);
      root.removeAttribute("data-busy");
    }
  });
}
