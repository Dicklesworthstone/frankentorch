import { escape } from "./layout";

/** The small tag on a figure. A picture needs none. */
export type Kind = "live" | "example" | "record";
const KIND: Record<Kind, string> = { live: "Runs in your browser", example: "Worked example", record: "From the record" };

export const icon = (name: keyof typeof ICONS) =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name]}</svg>`;
const ICONS = {
  search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/>',
  right: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  left: '<path d="M19 12H5M11 6l-6 6 6 6"/>',
  out: '<path d="M8 6h10v10M18 6 6 18"/>',
  pause: '<path d="M9 5v14M15 5v14"/>',
  play: '<path d="M8 5.5v13l10.5-6.5z"/>',
  redo: '<path d="M4 12a8 8 0 1 0 2.6-5.9M4 4v5h5"/>',
  menu: '<path d="M4 8h16M4 16h16"/>',
  check: '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
  cross: '<path d="M6 6l12 12M18 6 6 18"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/>',
  star: '<path d="m12 3.6 2.6 5.3 5.8.8-4.2 4.1 1 5.8-5.2-2.7-5.2 2.7 1-5.8-4.2-4.1 5.8-.8z"/>',
  step: '<path d="M6 5v14M10 5.5v13l9-6.5z"/>',
  shield: '<path d="M12 3 5 6v5c0 4.5 3 8 7 10 4-2 7-5.5 7-10V6z"/><path d="m9 12 2 2 4-4"/>',
  fork: '<path d="M6 3v12"/><circle cx="18" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M18 9a9 9 0 0 1-9 9"/>',
  chip: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
} as const;

/** A heading with one phrase picked out: `Same graph, *same gradients*.` */
export const title = (s: string) => escape(s).replace(/\*(.+?)\*/g, '<em class="g">$1</em>');

/** Inline copy: `code`, **bold** and [links](url). The text is ours, and is escaped all the same. */
export const copy = (s: string) =>
  escape(s)
    // Short code stays on one line, so `a + (b + c)` never splits; long names may still wrap.
    .replace(/`(.+?)`/g, (_, c: string) => `<code>${c.length <= 24 ? c.replaceAll(" ", " ") : c}</code>`)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(.+?)\]\((.+?)\)/g, (_, text, to) => `<a class="txt" href="${to}">${text}</a>`);

export interface Chapter {
  id: string;
  label: string;
  /** What the header calls it. */
  short: string;
  colour: string;
  title: string;
  thesis: string;
  sections: [id: string, label: string][];
}

/** The home page's chapters in order; a chapter's number is its place here. home.ts checks it renders them in this order. */
export const CHAPTER_ORDER = ["api", "lab", "replay", "parity", "guards", "speed", "start"] as const;
const numberOf = (c: Chapter) => {
  const i = (CHAPTER_ORDER as readonly string[]).indexOf(c.id);
  if (i < 0) throw Error(`parts: chapter ${c.id} is not in CHAPTER_ORDER`);
  return i + 1;
};

/** A chapter's opening: a large faint number, the title and thesis, and a chip for each section in it. */
export const chapterOpen = (c: Chapter, n = numberOf(c)) => `
<div class="chapter" data-chapter="${c.id}" style="--chapter:${c.colour}">
<section class="opener" aria-labelledby="${c.id}-title"><div class="wrap" id="${c.id}"><div class="opener-body reveal">
<span class="opener-num" aria-hidden="true">${String(n).padStart(2, "0")}</span>
<p class="kick small"><span class="joint on" aria-hidden="true"></span><span class="num">${String(n).padStart(2, "0")}</span><i aria-hidden="true"></i>${escape(c.label)}</p>
<h2 class="d2" id="${c.id}-title">${title(c.title)}</h2><p class="lede">${copy(c.thesis)}</p>
<nav class="opener-chips" aria-label="${escape(c.label)}: in this chapter">${c.sections
  .map(([id, label], i) => `<a href="#${id}"><span class="n">${n}.${i + 1}</span>${escape(label)}</a>`)
  .join("")}</nav></div></div></section>`;
export const chapterClose = "</div>";

export function section(o: {
  id: string;
  eyebrow: string;
  title: string;
  kicker?: string;
  more?: [text: string, href: string];
  body: string;
  layout?: "wide" | "split";
  /** 3 inside a chapter; 2 for a section that stands on its own, outside any chapter. */
  level?: 2 | 3;
}) {
  const h = `h${o.level ?? 3}`;
  const head = `<p class="kick small"><span class="joint on" aria-hidden="true"></span>${escape(o.eyebrow)}</p><${h} class="d3" id="${o.id}-title">${title(o.title)}</${h}>`;
  const more = o.more ? `<a class="more" href="${o.more[1]}">${escape(o.more[0])}${icon("right")}</a>` : "";
  const kicker = o.kicker ? `<p class="kicker">${copy(o.kicker)}</p>` : "";
  return o.layout === "split"
    ? `<section class="sec split" id="${o.id}" aria-labelledby="${o.id}-title"><div class="wrap split-grid"><div class="sec-head reveal">${head}${kicker}${more}</div><div class="sec-body">${o.body}</div></div></section>`
    : `<section class="sec" id="${o.id}" aria-labelledby="${o.id}-title"><div class="wrap"><div class="sec-head wide reveal"><div>${head}${kicker}</div>${more}</div><div class="sec-body">${o.body}</div></div></section>`;
}

/**
 * A figure: one line that says what to do with it, the thing itself, and a footnote where one helps.
 * The body is the figure's first state, written as its script would write it, so the figure keeps its
 * size when the script mounts.
 */
export function figure(o: {
  name: string;
  todo: string;
  kind?: Kind;
  note?: string;
  /** A footnote built as markup (a key, a strip of facts) rather than a sentence; used instead of `note`. */
  foot?: string;
  body: string;
  className?: string;
}) {
  const foot = o.foot ? `\n<figcaption class="fig-foot rich">${o.foot}</figcaption>` : o.note ? `\n<figcaption class="fig-foot">${copy(o.note)}</figcaption>` : "";
  return `<figure class="fig reveal ${o.className ?? ""}" id="fig-${o.name}" data-fig="${o.name}">
<header class="fig-head"><p class="todo">${escape(o.todo)}</p>${o.kind ? `<span class="tagged ${o.kind}">${KIND[o.kind]}</span>` : ""}</header>
<div class="fig-body">${o.body}</div>${foot}</figure>`;
}

/** One entry of a rich footnote: a small mark (with a class for its colour), a label, and what it says. */
export const footItem = (mark: string, label: string, text: string, tone = "") =>
  `<li><span class="fk-mark ${tone}" aria-hidden="true">${mark}</span><span class="fk-label">${escape(label)}</span><span class="fk-text">${copy(text)}</span></li>`;

export const seg = (name: string, label: string, options: [value: string, text: string][], on: string) =>
  `<div class="seg" role="group" aria-label="${escape(label)}" data-seg="${name}">${options
    .map(([v, text]) => `<button type="button" data-v="${v}" aria-pressed="${v === on}">${escape(text)}</button>`)
    .join("")}</div>`;

/**
 * A slider with its name and current value above it. The value is a span, not an <output>: an output
 * inside the label would take the label for itself and leave the slider unnamed. Screen readers get the
 * value from aria-valuetext, which `slider()` in figures/lib.ts keeps current.
 */
export const range = (name: string, label: string, min: number, max: number, step: number, value: number, shown: string) =>
  `<label class="range" data-range="${name}"><span><b id="range-${name}">${escape(label)}</b><span class="val" aria-hidden="true">${escape(shown)}</span></span><input type="range" autocomplete="off" aria-labelledby="range-${name}" min="${min}" max="${max}" step="${step}" value="${value}" aria-valuetext="${escape(shown)}" style="--p:${((value - min) / (max - min)) * 100}%"></label>`;

/**
 * An element whose words change as its figure is used (a status line, a readout), kept as tall as the most
 * it can say. `live` is the element the figure's script writes to, with its first words; each of `room` is
 * other markup it can show (with the longest numbers it can hold). The first words and each of `room` are
 * set in copies of the element in the same grid cell, out of sight and hidden from screen readers, so the
 * cell is as tall as the tallest of them at any width or text size, and a new message, or the first one
 * written over, never moves what is below. See `.sized` in home.css. A copy carries the element's class and
 * none of its other attributes, and its markup loses the `data-out` marks the script looks for; `first` is
 * the copy of the first words, where that takes more (one without a heading or a link).
 */
export function sized(o: { tag?: string; className: string; attrs?: string; wrap?: string; first?: string }, live: string, room: string[]) {
  const tag = o.tag ?? "p";
  const wrap = o.wrap ?? "div";
  const copies = [...new Set([o.first ?? live, ...room].map((r) => r.replace(/ data-out="[^"]*"/g, "")))].filter(Boolean);
  const own = o.className ? ` class="${o.className}"` : "";
  return `<${wrap} class="sized"><${tag}${own}${o.attrs ? ` ${o.attrs}` : ""}>${live}</${tag}>${copies
    .map((r) => `<${tag} class="${o.className ? `${o.className} ` : ""}sizer" aria-hidden="true">${r}</${tag}>`)
    .join("")}</${wrap}>`;
}

/** Copy-to-clipboard for a code box; site.js wires every `[data-copy]`. */
export const copyButton = `<button type="button" class="copy" data-copy>${icon("copy")}<span>Copy</span></button>`;
