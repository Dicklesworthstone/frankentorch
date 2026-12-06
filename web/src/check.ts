/**
 * Runs after every build: the pages exist, everything they and the stylesheets point at was emitted,
 * every link to a #fragment has a target on its page, and the engine's live column agreed with PyTorch
 * when the build ran it.
 */
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";

const out = resolve(import.meta.dir, "../out");
const problems: string[] = [];
const fail = (s: string) => problems.push(s);
const pages = { "/": "index.html", "/start/": "start/index.html", "/404": "404.html" } as const;
const html: Record<string, string> = {};
/** A JPEG's width and height, from its start-of-frame marker. */
function jpegSize(b: Uint8Array): { w: number; h: number } | undefined {
  if (b[0] !== 0xff || b[1] !== 0xd8) return undefined;
  for (let i = 2; i + 9 < b.length; ) {
    if (b[i] !== 0xff) return undefined;
    const marker = b[i + 1]!;
    const len = (b[i + 2]! << 8) | b[i + 3]!;
    if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc)
      return { h: (b[i + 5]! << 8) | b[i + 6]!, w: (b[i + 7]! << 8) | b[i + 8]! };
    i += 2 + len;
  }
  return undefined;
}
const idsOf = (page: string) => new Set([...page.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]));
const fileFor = (ref: string) => (ref.endsWith("/") ? join(out, ref, "index.html") : join(out, ref));

for (const [route, file] of Object.entries(pages)) {
  const path = join(out, file);
  if (!existsSync(path)) fail(`${route}: ${file} was not built`);
  else html[route] = readFileSync(path, "utf8");
}

for (const [route, page] of Object.entries(html)) {
  // Local addresses in src, href and the engine config must all exist in out/.
  const local = [...page.matchAll(/(?:src|href)="(\/[^"#]*)"/g), ...page.matchAll(/"(\/assets\/[^"]+)"/g)].map((m) => m[1]!.split("?")[0]!);
  for (const ref of new Set(local)) if (!existsSync(fileFor(ref))) fail(`${route}: ${ref} is linked but was not emitted`);
  // Fragments: on this page (#id) and on another (/start/#install).
  const ids = idsOf(page);
  for (const m of page.matchAll(/href="#([^"]+)"/g)) if (!ids.has(m[1]!)) fail(`${route}: #${m[1]} has no target`);
  for (const m of page.matchAll(/href="(\/[^"#]*)#([^"]+)"/g)) {
    const target = html[m[1]!];
    if (!target) fail(`${route}: ${m[1]}#${m[2]} points at a page this check doesn't know`);
    else if (!idsOf(target).has(m[2]!)) fail(`${route}: ${m[1]}#${m[2]} has no target`);
  }
  for (const bad of ["undefined", "[object Object]", "NaN%", "null</"]) if (page.includes(bad)) fail(`${route}: "${bad}" appears in the page`);
  if (!/<h1[\s>]/.test(page)) fail(`${route}: no h1`);
  // Both share images must exist, and be the sizes the page's tags declare.
  for (const [tag, w, h] of [["og:image", 1200, 630], ["twitter:image", 1200, 600]] as const) {
    const src = page.match(new RegExp(`(?:property|name)="${tag}" content="https?://[^/"]+(/[^"?]+)`))?.[1];
    const size = src && existsSync(join(out, src)) ? jpegSize(readFileSync(join(out, src))) : undefined;
    if (!size) fail(`${route}: ${tag} ${src ?? "(no tag)"} is missing; run \`bun run stills\``);
    else if (size.w !== w || size.h !== h) fail(`${route}: ${tag} ${src} is ${size.w} × ${size.h}, not ${w} × ${h}`);
  }
}

// The stylesheets' url(…) references: the fonts, mostly.
for (const sheet of ["site.css", "home.css"]) {
  const text = existsSync(join(out, sheet)) ? readFileSync(join(out, sheet), "utf8") : "";
  if (!text) fail(`${sheet} was not emitted`);
  for (const m of text.matchAll(/url\((\/[^)"']+)\)/g)) if (!existsSync(fileFor(m[1]!.split("?")[0]!))) fail(`${sheet}: ${m[1]} was not emitted`);
}

const home = html["/"] ?? "";
// The fixed engine's column: every value it computed at build time must have matched PyTorch.
const ft = [...home.matchAll(/<div class="case-v ft"[^>]*>([\s\S]*?)<\/div>/g)].map((m) => m[1]!);
if (ft.length !== 6) fail(`casebook: expected 6 rows, found ${ft.length}`);
for (const [i, cell] of ft.entries()) if (/class="(?:[^"]* )?no\b/.test(cell)) fail(`casebook row ${i + 1}: the engine disagreed with PyTorch at build time`);
const config = home.match(/<script type="application\/json" id="ft-config">(.*?)<\/script>/)?.[1];
if (!config) fail("home: no engine config");
else for (const [k, v] of Object.entries(JSON.parse(config) as Record<string, string>)) if (!existsSync(join(out, v))) fail(`engine config ${k}: ${v} missing`);

if (problems.length) {
  console.error(`Check failed:\n  ${problems.join("\n  ")}`);
  process.exit(1);
}
console.log(`Check passed: ${Object.keys(pages).length} pages, every link, fragment and asset present, the casebook agreed with PyTorch.`);
