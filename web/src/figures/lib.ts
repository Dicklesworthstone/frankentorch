/** Small shared pieces for the figures. */

export const reduced = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;

export const $ = <T extends Element = HTMLElement>(root: ParentNode, selector: string): T => {
  const el = root.querySelector<T>(selector);
  if (!el) throw Error("Missing " + selector);
  return el;
};
export const $$ = <T extends Element = HTMLElement>(root: ParentNode, selector: string): T[] => [...root.querySelectorAll<T>(selector)];
export const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
/** An error as the sentence a figure shows. The engine's errors are written to be shown as they are. */
export const problem = (error: unknown) => (error instanceof Error ? error.message : String(error));

/**
 * Runs `fn` in a frame of its own: jobs wait in one queue shared by the page, and one runs just after each
 * frame is drawn. Work that would otherwise pile into one frame (figures mounting together, data files
 * arriving together) is spread over several, so no single frame grows long on a slow phone.
 */
const jobs: (() => void)[] = [];
let pumping = false;
export function slot(fn: () => void) {
  jobs.push(fn);
  if (pumping) return;
  pumping = true;
  const next = () =>
    requestAnimationFrame(() =>
      setTimeout(() => {
        try {
          jobs.shift()?.();
        } finally {
          // A job that throws still hands the next frame to the one after it.
          if (jobs.length) next();
          else pumping = false;
        }
      }, 0),
    );
  next();
}
/** Resolves in a slot: code after `await fresh()` runs in a frame of its own. */
export const fresh = () => new Promise<void>((resolve) => slot(resolve));

/**
 * Fetches a JSON file the build emitted; a failed download rejects with a sentence. The caller hears back in
 * a frame after the one that parsed the file, so parsing it and putting it on the page never share a frame.
 */
export async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url).catch(() => {
    throw Error("A data file didn't download.");
  });
  if (!res.ok) throw Error(`A data file didn't download (HTTP ${res.status}).`);
  const data = (await res.json()) as T;
  await fresh();
  return data;
}

/** Wires a segmented control: clicking a button presses it and reports its value. */
export function segmented(root: ParentNode, name: string, on: (value: string) => void) {
  const group = $(root, `[data-seg="${name}"]`);
  const buttons = $$<HTMLButtonElement>(group, "button");
  for (const b of buttons)
    b.addEventListener("click", () => {
      if (b.getAttribute("aria-pressed") === "true") return;
      for (const o of buttons) o.setAttribute("aria-pressed", String(o === b));
      on(b.dataset.v!);
    });
  return {
    set(value: string) {
      for (const o of buttons) o.setAttribute("aria-pressed", String(o.dataset.v === value));
    },
  };
}

/**
 * Marks a button unavailable without disabling it. A disabled button drops keyboard focus to the page,
 * so a keyboard user would lose their place each time a run starts; click handlers check `blocked`.
 */
export function hold(button: HTMLElement, on: boolean) {
  if (on) button.setAttribute("aria-disabled", "true");
  else button.removeAttribute("aria-disabled");
}
export const blocked = (button: HTMLElement) => button.getAttribute("aria-disabled") === "true";

/** Wires a range: the track fills to the thumb, the value beside the name shows `show(value)`, and `on` hears settled values. */
export function slider(root: ParentNode, name: string, show: (v: number) => string, on: (v: number) => void, live?: (v: number) => void) {
  const label = $(root, `[data-range="${name}"]`);
  const input = $<HTMLInputElement>(label, "input");
  const out = $(label, ".val");
  input.setAttribute("aria-valuetext", show(Number(input.value)));
  const paint = () => {
    const v = Number(input.value);
    const p = ((v - Number(input.min)) / (Number(input.max) - Number(input.min))) * 100;
    input.style.setProperty("--p", `${p}%`);
    out.textContent = show(v);
    input.setAttribute("aria-valuetext", show(v));
    live?.(v);
  };
  input.addEventListener("input", paint);
  input.addEventListener("change", () => on(Number(input.value)));
  return input;
}

/**
 * Runs `fn` in a long idle spell, 40 ms with nothing to draw, so never while the page scrolls or animates:
 * for work a figure will want soon but doesn't need in order to open. It looks at the next idle moment and,
 * if that is short, looks again LOOK ms later, so a long scroll costs a few looks a second, not one a frame.
 * Without requestIdleCallback it doesn't run, and the work waits until it is needed.
 */
const LOOK = 200;
export function whenIdle(fn: () => void) {
  if (typeof requestIdleCallback !== "function") return;
  const look = () => requestIdleCallback((d) => (d.timeRemaining() >= 40 ? fn() : setTimeout(look, LOOK)));
  look();
}

/** Runs `fn` once the element is at least partly on screen. */
export function seen(el: Element, fn: () => void) {
  const watch = new IntersectionObserver((list) => {
    if (!list.at(-1)!.isIntersecting) return;
    watch.disconnect();
    fn();
  }, { threshold: 0.2 });
  watch.observe(el);
}
