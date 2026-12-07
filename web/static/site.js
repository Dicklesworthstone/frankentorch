// Every page: the header, its progress line, the menu, the guide's contents marker and copy buttons.
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------- Header ---------- */
// Past its first 24 px the page gives the header its background and progress line. An observer watches a
// 24 px strip at the top of the page, so nothing is read while the page scrolls: the strip is in view,
// touching the viewport's top edge included, exactly when scrollY ≤ 24.
const strip = document.createElement("div");
strip.style.cssText = "position:absolute;top:0;left:0;width:1px;height:24px;visibility:hidden;pointer-events:none";
document.body.prepend(strip);
document.body.classList.toggle("scrolled", scrollY > 24);
new IntersectionObserver((entries) => document.body.classList.toggle("scrolled", !entries[entries.length - 1].isIntersecting)).observe(strip);

// The progress line, and the flame's core flickering a little as the page moves. Where scroll timelines
// exist, site.css runs both on the compositor. Elsewhere they are written here once a frame, to layers of
// their own, from a page height measured only when the page or the window changes size.
const blaze = $(".top .blaze");
if (blaze && !calm) blaze.classList.add("burning");
if (!CSS.supports("(animation-timeline: scroll()) and (animation-range: 0px 1px)")) {
  const bar = $(".progress i");
  const flick = blaze && !calm ? $(".flick", blaze) : null;
  let height = 0;
  let queued = 0;
  const follow = () => {
    queued = 0;
    const room = height - innerHeight;
    if (bar) bar.style.transform = `scaleX(${room > 0 ? Math.min(1, scrollY / room) : 0})`;
    if (flick) flick.style.transform = `scale(${(1 + Math.sin(scrollY / 40) * 0.08).toFixed(3)}, ${(1 + Math.cos(scrollY / 55) * 0.1).toFixed(3)})`;
  };
  const measure = () => {
    height = document.documentElement.scrollHeight;
    follow();
  };
  new ResizeObserver(measure).observe(document.documentElement);
  addEventListener("resize", measure);
  addEventListener("scroll", () => (queued ||= requestAnimationFrame(follow)), { passive: true });
  measure();
}

const menu = $(".menu");
if (menu) {
  addEventListener("click", (event) => {
    if (menu.open && (!menu.contains(event.target) || event.target.closest("a"))) menu.open = false;
  });
  // iOS Safari sends no click to the window for a tap on plain text, but it does send the pointer down.
  addEventListener(
    "pointerdown",
    (event) => {
      if (menu.open && !menu.contains(event.target)) menu.open = false;
    },
    { passive: true },
  );
  addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !menu.open) return;
    menu.open = false;
    $("summary", menu).focus();
  });
  // Tabbing out of the open menu closes it, so it doesn't cover what the focus moved to.
  menu.addEventListener("focusout", (event) => {
    if (menu.open && event.relatedTarget && !menu.contains(event.relatedTarget)) menu.open = false;
  });
}

/* ---------- Copy ---------- */
for (const button of $$("[data-copy]")) {
  let reset = 0;
  button.addEventListener("click", async () => {
    const code = button.closest(".codebox")?.querySelector("pre");
    if (!code) return;
    const label = $("span", button);
    // Short code is set with no-break spaces, and a blank line holds one space to keep its height.
    const text = code.innerText.replace(/ /g, " ").replace(/ +$/gm, "").trimEnd();
    try {
      await navigator.clipboard.writeText(text);
      button.dataset.done = "";
      label.textContent = "Copied";
    } catch {
      label.textContent = "Select and copy";
    }
    clearTimeout(reset);
    reset = setTimeout(() => {
      delete button.dataset.done;
      label.textContent = "Copy";
    }, 1600);
  });
}

/* ---------- The guide's contents ---------- */
// Marks the last heading whose top is above a line 30% of the way down the window, or else the first. An
// observer does the measuring, so nothing reads the layout while the page scrolls. Its root runs from the
// line to far below the page: a heading's top is above the line exactly when the heading isn't wholly
// inside the root. A heading with no box (display: none) is outside it, so it counts as above, as its empty
// rectangle at the top of the window did. Chrome puts the root's edge on a whole pixel, so when 30% of the
// window isn't whole the line sits less than a pixel higher; and the marker moves the frame after a crossing.
const toc = $$(".toc a");
if (toc.length) {
  const targets = toc.map((a) => document.getElementById(a.getAttribute("href").slice(1)));
  const above = new Set();
  let at = -1;
  const mark = () => {
    let next = 0;
    targets.forEach((t, i) => {
      if (t && above.has(t)) next = i;
    });
    if (next === at) return;
    at = next;
    toc.forEach((a, i) => (i === at ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current")));
  };
  const line = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (e.isIntersecting && e.intersectionRatio === 1) above.delete(e.target);
        else above.add(e.target);
      }
      mark();
    },
    // Both thresholds: Chrome counts a target as intersecting only once it reaches the lowest one.
    { rootMargin: "-30% 0px 1000000px 0px", threshold: [0, 1] },
  );
  for (const t of targets) if (t) line.observe(t);
  mark();
}
