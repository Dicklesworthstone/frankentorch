import { icon } from "./parts";

export const origin = "https://frankentorch.com";
/** Where this build is served. Link previews are fetched from here; the canonical address is always `origin`. */
export const host = process.env.SITE_ORIGIN?.replace(/\/$/, "") || origin;
export const repo = "https://github.com/Dicklesworthstone/frankentorch";
export const escape = (s: string) =>
  s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

const outer = `<path class="outer" d="M13 1c1.600 5.200 9 9.300 9 18.400C22 25.800 18 31 13 31S4 25.800 4 19.600c0-4.400 2.300-7.400 4.600-9.600.4 3 1.600 4.600 3.400 5.400C11.300 10.300 11.600 5.600 13 1z"/>`;
const core = `<path class="core" d="M13 16.800c2.300 2.200 4.600 4.300 4.600 7.200 0 2.900-2.100 4.800-4.600 4.800s-4.600-1.900-4.600-4.800c0-2.900 2.300-5 4.600-7.200z"/>`;
const seam = `<path class="seam" d="M5.200 21.600h15.600M8.200 19.600v4M11.400 19.600v4M14.600 19.600v4M17.800 19.600v4"/>`;
/** A flame with a stitched seam across it. */
export const mark = `<svg class="mark" viewBox="0 0 26 32" aria-hidden="true">${outer}${core}${seam}</svg>`;
/**
 * The header's flame: the same three paths, each in its own drawing, stacked. Its core flickers as the page
 * scrolls, and on a layer of its own between the flame and the seam that costs no layout or repaint.
 */
const blaze = `<span class="mark blaze" aria-hidden="true"><svg viewBox="0 0 26 32">${outer}</svg><span class="flick"><span><svg viewBox="0 0 26 32">${core}</svg></span></span><svg viewBox="0 0 26 32">${seam}</svg></span>`;

export interface Shell {
  title: string;
  path: string;
  body: string;
  description?: string;
  /** The middle of the header: the chapters of the home page, or the site's pages. */
  nav?: string;
  head?: string;
  solid?: boolean;
  /** The 404 page: served at whatever address was missing, so it names no address of its own and asks not to be indexed. */
  missing?: boolean;
  /** The page's share images: 1200 × 630 for Open Graph, 1200 × 600 for X, with their hashes in the address. */
  share: { og: string; x: string; alt: string };
  version: (file: string) => string;
}

export const DESCRIPTION =
  "PyTorch's API, rebuilt in Rust from the ground up: tensors, autograd, nn, optim and data, with no Python or C++ runtime. Gradients come back in a fixed order with a record of every step, and the numerics are checked against PyTorch itself.";

const pages = (path: string) =>
  [
    ["/", "Overview"],
    ["/start/", "Get started"],
  ]
    .map(
      ([to, label]) =>
        `<a href="${to}"${path === to ? ' aria-current="page"' : ""}><span class="joint" aria-hidden="true"></span>${label}</a>`,
    )
    .join("");

/**
 * The faces every page's first screen sets text in, at every window size: Inter and JetBrains Mono, Latin.
 * Fetched alongside the stylesheet rather than when layout first meets them, they are in hand for the first
 * layout, so the page isn't laid out again when they arrive. The Greek faces load only if some text needs
 * them, and no page's text does.
 */
const FIRST_SCREEN_FONTS = ["/fonts/inter-latin.woff2", "/fonts/mono-latin.woff2"];

export function shell(o: Shell) {
  const description = o.description ?? DESCRIPTION;
  const full = o.path === "/" ? o.title : `${o.title} · FrankenTorch`;
  const guide = o.path === "/start/" ? "" : `<a class="guide" href="/start/">Get started</a>`;
  // `fill-window`: the 404 page's main takes the slack of a tall window (site.css).
  const classes = [o.solid ? "solid" : "", o.missing ? "fill-window" : ""].filter(Boolean).join(" ");
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><meta name="theme-color" content="#050806"><title>${escape(full)}</title><meta name="description" content="${escape(description)}">${o.missing ? '<meta name="robots" content="noindex">' : `<link rel="canonical" href="${origin + o.path}">`}<meta property="og:type" content="website"><meta property="og:site_name" content="FrankenTorch"><meta property="og:title" content="${escape(full)}"><meta property="og:description" content="${escape(description)}">${o.missing ? "" : `<meta property="og:url" content="${host + o.path}">`}<meta property="og:image" content="${host + o.share.og}"><meta property="og:image:type" content="image/jpeg"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta property="og:image:alt" content="${escape(o.share.alt)}"><meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="${escape(full)}"><meta name="twitter:description" content="${escape(description)}"><meta name="twitter:image" content="${host + o.share.x}"><meta name="twitter:image:alt" content="${escape(o.share.alt)}"><link rel="icon" href="/icon.svg" type="image/svg+xml">${FIRST_SCREEN_FONTS.map((f) => `<link rel="preload" href="${o.version(f)}" as="font" type="font/woff2" crossorigin>`).join("")}<link rel="stylesheet" href="${o.version("/site.css")}">${o.head ?? ""}<script type="module" src="${o.version("/site.js")}"></script></head>
<body${classes ? ` class="${classes}"` : ""}><a class="skip" href="#main">Skip to content</a><header class="top"><div class="bar"><a href="/" class="brand" aria-label="FrankenTorch home">${blaze}FrankenTorch</a><nav class="chapters" aria-label="${o.nav ? "Chapters" : "Site"}">${o.nav ?? pages(o.path)}</nav><div class="tools">${guide}<a class="btn go sm" href="${repo}">GitHub${icon("out")}</a><details class="menu"><summary aria-label="Menu">${icon("menu")}</summary><nav aria-label="Menu">${o.nav ? `${o.nav}<a href="/start/"><span class="joint" aria-hidden="true"></span>The full guide</a>` : pages(o.path)}<a class="btn go" href="${repo}">GitHub${icon("out")}</a></nav></details></div></div><span class="progress" aria-hidden="true"><i></i></span></header>
<main id="main">${o.body}</main><footer class="end"><div class="wrap"><div class="end-id"><a href="/" class="brand">${mark}FrankenTorch</a><span>PyTorch's API in Rust. Built in the open.</span></div><nav class="end-links" aria-label="Footer"><a href="/start/">Get started</a><a href="https://crates.io/crates/frankentorch-api">crates.io</a><a href="${repo}">GitHub</a><a href="${repo}/blob/main/LICENSE">License</a></nav></div></footer></body></html>`;
}
