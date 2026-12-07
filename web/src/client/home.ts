/** The home page's behaviour: entrances, the chapter marker, and figures that load as they come near. */
import { fresh } from "../figures/lib";

type Figure = { default: (root: HTMLElement) => void };
const figures: Record<string, () => Promise<Figure>> = {
  trainer: () => import("../figures/trainer"),
  pair: () => import("../figures/pair"),
  lookup: () => import("../figures/lookup"),
  tape: () => import("../figures/tape"),
  order: () => import("../figures/order"),
  casebook: () => import("../figures/casebook"),
  inplace: () => import("../figures/inplace"),
  stack: () => import("../figures/stack"),
  digits: () => import("../figures/digits"),
  weights: () => import("../figures/weights"),
  newton: () => import("../figures/newton"),
  race: () => import("../figures/race"),
  filter: () => import("../figures/filter"),
  schedules: () => import("../figures/schedules"),
};

// Figures that come near together mount one at a time, each in a frame of its own: starting several in
// one frame can make that frame long on a slow phone. Their code downloads meanwhile, all at once, and each
// takes the next free frame once its own code is here, so a download that stalls holds up no other figure.
// A failed download is reported in its figure's frame.
async function mount(el: HTMLElement, loading: Promise<Figure>) {
  try {
    // `finally` waits for the frame whether the code came or not, then passes on the code or the failure.
    const { default: start } = await loading.finally(fresh);
    start(el);
    el.dataset.ready = "";
  } catch (error) {
    console.error(`Figure ${el.dataset.fig} did not start`, error);
    const note = document.createElement("p");
    note.className = "fig-error";
    note.textContent = "This part didn’t load. Reloading the page usually brings it back.";
    el.append(note);
  }
}
// Figures already started: one report can list a figure more than once (in, out and in again), and each
// figure mounts once.
const started = new WeakSet<Element>();
const near = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (!e.isIntersecting || started.has(e.target)) continue;
      started.add(e.target);
      near.unobserve(e.target);
      const el = e.target as HTMLElement;
      // A figure drawn by the markup and the CSS alone has no code to mount.
      const loading = figures[el.dataset.fig!]?.();
      if (loading) void mount(el, loading);
    }
  },
  { rootMargin: "900px 0px" },
);
for (const el of document.querySelectorAll<HTMLElement>("[data-fig]")) near.observe(el);

// Entrances. Content rises into place as it comes into view (`.seen`; the motion is in the CSS). That suits
// reading down the page. When the page is flung, the same fade is still running while its content crosses
// most of the window, and a screenful of it reads as flashing. So the pace the page brings content in at is
// measured, by the time it takes to come from a window and a half away to half a window away, and content
// arriving faster than FAST windows a second is shown at once while still out of sight (`.early`). It gets
// `.seen` in view all the same, for anything that plays then.
const FAST = 0.6;
const reveals = [...document.querySelectorAll(".reveal")];
const shown = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      shown.unobserve(e.target);
      e.target.classList.add("seen");
    }
  },
  { rootMargin: "0px 0px -6% 0px", threshold: 0.02 },
);
const farSince = new Map<Element, number>();
const far = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (e.isIntersecting) farSince.set(e.target, e.time);
      else farSince.delete(e.target);
    }
  },
  { rootMargin: "150% 0px" },
);
// Content already within half a window when the page opens keeps its entrance.
const opening = new Set(reveals);
const nearing = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      const first = opening.delete(e.target);
      if (!e.isIntersecting) continue;
      const since = farSince.get(e.target);
      // One window crossed in this many seconds; none at all when it arrived from beyond both in one frame.
      const took = since === undefined ? 0 : (e.time - since) / 1000;
      if (!first && took < 1 / FAST) e.target.classList.add("early");
      nearing.unobserve(e.target);
      far.unobserve(e.target);
      farSince.delete(e.target);
    }
  },
  { rootMargin: "50% 0px" },
);
for (const el of reveals) {
  shown.observe(el);
  far.observe(el);
  nearing.observe(el);
}

// Marks the chapter being read, in the header: the first chapter, in page order, whose top is at or above a
// line 42% of the way down the window and whose bottom is below it. An observer does the measuring, so
// nothing reads the layout while the page scrolls. Its root runs from far above the page down to the line:
// a chapter touches the root (edges count) exactly when its top is at or above the line, and lies wholly
// inside it exactly when its bottom is too. Chrome puts the root's edge on a whole pixel, so when 42% of the
// window isn't whole the line sits less than a pixel lower; and the marker moves the frame after a crossing.
const spies = [...document.querySelectorAll<HTMLElement>("[data-spy]")];
const chapters = [...document.querySelectorAll<HTMLElement>("[data-chapter]")];
const reading = new Set<Element>();
let current = "";
const spy = () => {
  const id = chapters.find((c) => reading.has(c))?.dataset.chapter ?? "";
  if (id === current) return;
  current = id;
  for (const a of spies) {
    if (a.dataset.spy === id) a.setAttribute("aria-current", "true");
    else a.removeAttribute("aria-current");
  }
};
const line = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (e.isIntersecting && e.intersectionRatio < 1) reading.add(e.target);
      else reading.delete(e.target);
    }
    spy();
  },
  // Both thresholds: Chrome counts a target as intersecting only once it reaches the lowest one.
  { rootMargin: "1000000px 0px -58% 0px", threshold: [0, 1] },
);
for (const c of chapters) line.observe(c);
