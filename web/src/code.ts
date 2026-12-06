/** Code on the page: the Rust comes from compiled examples, and every block is highlighted at build time. */
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { escape } from "./layout";
import { copyButton } from "./parts";

export type Lang = "rust" | "python" | "toml";
const examples = resolve(import.meta.dir, "../engine/examples");

/**
 * The lines of an example between `// site:begin name` and `// site:end`, dedented, without the
 * stretches between `// site:skip` and `// site:resume` (bookkeeping the example needs and the page doesn't).
 */
export function snippet(file: string, name: string): string {
  const text = readFileSync(join(examples, `${file}.rs`), "utf8").split("\n");
  const start = text.findIndex((l) => l.trim() === `// site:begin ${name}`);
  const end = text.findIndex((l, i) => i > start && l.trim() === "// site:end");
  if (start < 0 || end < 0) throw Error(`code: no site:begin ${name} … site:end in examples/${file}.rs`);
  const kept: string[] = [];
  let skipping = false;
  for (const line of text.slice(start + 1, end)) {
    if (line.trim() === "// site:skip") skipping = true;
    else if (line.trim() === "// site:resume") skipping = false;
    else if (!skipping) kept.push(line);
  }
  const indent = Math.min(...kept.filter((l) => l.trim()).map((l) => l.match(/^ */)![0].length));
  return kept.map((l) => l.slice(indent)).join("\n");
}

/** The hash `bun run examples` records for an example's source, so the build can tell when it changed. */
export const sourceHash = (text: string) => Bun.hash(text).toString(16).padStart(16, "0");

/** What an example printed when `bun run examples` last ran it. Stops the build if that output is older than the source. */
export function output(file: string): string {
  const path = join(examples, "out", `${file}.txt`);
  const stamps = join(examples, "out", "sources.json");
  if (!existsSync(path) || !existsSync(stamps)) throw Error(`code: examples/out/${file}.txt is missing; run \`bun run examples\``);
  const recorded = (JSON.parse(readFileSync(stamps, "utf8")) as { examples?: Record<string, string> }).examples?.[file];
  if (recorded !== sourceHash(readFileSync(join(examples, `${file}.rs`), "utf8")))
    throw Error(`code: examples/${file}.rs changed after its output was recorded; run \`bun run examples\``);
  return readFileSync(path, "utf8").trimEnd();
}

const RUST_KEYWORDS = new Set(
  "as break const continue crate else enum fn for if impl in let loop match mod move mut pub ref return self Self static struct trait type use where while dyn async await unsafe".split(" "),
);
const PY_KEYWORDS = new Set("import from as def return for in while if else elif lambda with class pass not and or is".split(" "));
const CONSTANTS = new Set("true false None True False Some Ok Err".split(" "));

const TOKEN: Record<Lang, RegExp> = {
  rust: /(\/\/[^\n]*)|("(?:\\.|[^"\\])*")|(\b\d[\d_]*(?:\.\d+)?(?:e-?\d+)?(?:f32|f64|usize|u64|i64)?\b)|(\b[A-Za-z_][A-Za-z0-9_]*!?)/g,
  python: /(#[^\n]*)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(\b\d[\d_]*(?:\.\d+)?(?:e-?\d+)?\b)|(\b[A-Za-z_][A-Za-z0-9_]*)/g,
  toml: /(#[^\n]*)|("(?:\\.|[^"\\])*")|(\b\d[\d.]*\b)|(^\[[^\]\n]+\]|^[a-z][\w-]*(?= =))/gm,
};

/** Highlights one block: comments, strings, numbers, keywords, constants, types and called functions. */
export function highlight(source: string, lang: Lang): string {
  const re = TOKEN[lang];
  let html = "";
  let at = 0;
  for (const m of source.matchAll(re)) {
    const i = m.index!;
    html += escape(source.slice(at, i));
    at = i + m[0].length;
    const text = escape(m[0]);
    if (m[1]) html += `<span class="c">${text}</span>`;
    else if (m[2]) html += `<span class="s">${text}</span>`;
    else if (m[3]) html += `<span class="n">${text}</span>`;
    else if (lang === "toml") html += `<span class="k">${text}</span>`;
    else {
      const word = m[0];
      const next = source[at];
      if ((lang === "rust" ? RUST_KEYWORDS : PY_KEYWORDS).has(word)) html += `<span class="k">${text}</span>`;
      else if (CONSTANTS.has(word)) html += `<span class="n">${text}</span>`;
      else if (word.endsWith("!") || next === "(") html += `<span class="f">${text}</span>`;
      else if (/^[A-Z]/.test(word)) html += `<span class="t">${text}</span>`;
      else html += text;
    }
  }
  html += escape(source.slice(at));
  return html;
}

/** A block whose lines can be lit from outside: each line is a span with its index. */
export function lined(source: string, lang: Lang, marks: (string | undefined)[] = []): string {
  return highlight(source, lang)
    .split("\n")
    .map((line, i) => `<span class="line"${marks[i] ? ` data-pair="${marks[i]}"` : ""}>${line || " "}</span>`)
    .join("");
}

export function codebox(o: { label: string; source: string; lang: Lang; copy?: boolean; marks?: (string | undefined)[]; className?: string }) {
  return `<div class="codebox ${o.className ?? ""}"><header><span>${escape(o.label)}</span>${o.copy === false ? "" : copyButton}</header><pre class="code" tabindex="0"><code>${lined(o.source, o.lang, o.marks)}</code></pre></div>`;
}

/**
 * Marks matching lines of two programs with the same pair key, so hovering one lights the other.
 * Each pair names a fragment of a Rust line and a fragment of a Python line; a fragment that
 * appears nowhere stops the build, so a pairing cannot silently rot when an example changes.
 */
export function pairLines(rust: string, python: string, pairs: [rust: string, python: string][]) {
  const r = rust.split("\n");
  const p = python.split("\n");
  const rm: (string | undefined)[] = Array(r.length);
  const pm: (string | undefined)[] = Array(p.length);
  pairs.forEach(([a, b], k) => {
    const ri = r.findIndex((l) => l.includes(a));
    const pi = p.findIndex((l) => l.includes(b));
    if (ri < 0 || pi < 0) throw Error(`code: pair ${k} matches nothing: ${ri < 0 ? a : b}`);
    rm[ri] = pm[pi] = `p${k}`;
  });
  return { rust: rm, python: pm };
}
