/**
 * Every learning-rate scheduler in ft-optim, stepped through one run by the engine. The period slider sets
 * each one's pace; every move asks the engine again (one request in flight, the latest value next), and
 * the fifteen curves, their numbers and the selected one's Rust are rewritten from its answer.
 */
import { call } from "../client/engine";
import { SCHEDULES, SCHEDULE_FIRST, rateText, scheduleCall, schedulePaths, scheduleRange, scheduleTicks, schedulesRequest, type ScheduleRun } from "../labs";
import { $, $$, problem, slider } from "./lib";

export default function schedules(root: HTMLElement) {
  const out = (name: string) => $(root, `[data-out="${name}"]`);
  const cards = $$<HTMLButtonElement>(root, "button.sc");
  let selected = SCHEDULE_FIRST;
  let run: ScheduleRun | undefined;
  function detail() {
    const s = run?.schedules.find((x) => x.name === selected);
    // Until the engine first answers, the calls as the page was built.
    const card = cards.find((c) => c.dataset.name === selected)!;
    const { code, note } = s ? scheduleCall(s) : { code: card.dataset.call ?? "", note: card.dataset.note ?? "" };
    out("call").textContent = code;
    out("note").textContent = note;
    if (s) out("peak").textContent = `peak ${rateText(s.peak)}, ends at ${rateText(s.last)}`;
  }
  function draw(r: ScheduleRun) {
    run = r;
    const ticks = scheduleTicks(r.period, r.epochs);
    for (const card of cards) {
      const s = r.schedules.find((x) => x.name === card.dataset.name);
      if (!s) continue;
      const p = schedulePaths(s, r.lr);
      card.querySelector(".tk")!.setAttribute("d", ticks);
      card.querySelector(".ar")!.setAttribute("d", p.area);
      card.querySelector(".ln")!.setAttribute("d", p.line);
      card.querySelector(".wt")?.setAttribute("d", p.watched);
      card.querySelector(".sc-range")!.textContent = scheduleRange(s);
    }
    root.dataset.fp = r.fingerprint;
    out("period").textContent = String(r.period);
    detail();
  }

  root.addEventListener("click", (e) => {
    const card = (e.target as Element).closest<HTMLButtonElement>("button.sc");
    if (!card) return;
    selected = card.dataset.name!;
    for (const c of cards) c.setAttribute("aria-pressed", String(c === card));
    detail();
  });

  // One request at a time; a value that arrives meanwhile waits, and only the latest is sent.
  let busy = false;
  let wanted: number | null = null;
  let latest: number = SCHEDULES.period;
  async function ask(period: number) {
    if (period === latest) return;
    latest = period;
    if (busy) {
      wanted = period;
      return;
    }
    busy = true;
    root.setAttribute("data-busy", "");
    try {
      const { result, ms } = await call<ScheduleRun>(schedulesRequest(period));
      if (wanted === null) draw(result);
      out("status").textContent = `All 15 stepped through ${result.epochs} epochs in this tab, ${Math.round(ms)} ms.`;
    } catch (error) {
      out("status").textContent = problem(error);
    } finally {
      busy = false;
      root.removeAttribute("data-busy");
      if (wanted !== null) {
        const next = wanted;
        wanted = null;
        latest = NaN;
        void ask(next);
      }
    }
  }
  slider(root, "period", (v) => `${v} epochs`, (v) => void ask(v), (v) => void ask(v));
  detail();
}
