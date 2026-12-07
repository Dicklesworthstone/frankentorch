/**
 * Numbers about FrankenTorch, read from the repository when the site is built, so that a count on
 * the page cannot drift from the code. The build stops if a pattern stops matching.
 */
import { readFileSync, readdirSync, statSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";

const repoRoot = resolve(import.meta.dir, "../..");
const crates = join(repoRoot, "crates");

function walk(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    if (name === "target" || name.startsWith(".")) continue;
    const path = join(dir, name);
    if (statSync(path).isDirectory()) walk(path, out);
    else if (name.endsWith(".rs")) out.push(path);
  }
  return out;
}
const read = (path: string) => readFileSync(path, "utf8");
const lines = (text: string) => text.split("\n").length - (text.endsWith("\n") ? 1 : 0);

/**
 * A file up to its first top-level `#[cfg(test)] mod …`, so test helpers don't count as API. Everything
 * after that line goes too: the crates read for the API keep their test module last. (ft-conformance
 * doesn't, but only its unsafe-code attributes are read through this, and it forbids unsafe code.)
 */
function withoutTests(text: string): string {
  const marker = "\n#[cfg(test)]\n";
  let from = 0;
  for (;;) {
    const at = text.indexOf(marker, from);
    if (at < 0) return text;
    let i = at + marker.length;
    // Skip attributes, which may span lines and nest brackets: #[allow(\n a,\n b,\n)]
    while (text.startsWith("#[", i) || text.startsWith("#![", i)) {
      let depth = 0;
      for (; i < text.length; i++) {
        const c = text[i];
        if (c === "[") depth++;
        else if (c === "]" && --depth === 0) break;
      }
      i = text.indexOf("\n", i) + 1;
    }
    if (/^(pub )?mod \w+/.test(text.slice(i, i + 40))) return text.slice(0, at);
    from = at + marker.length;
  }
}

function need<T>(value: T[], what: string, min: number): T[] {
  if (value.length < min) throw Error(`facts: expected at least ${min} ${what}, found ${value.length}. Did the source change shape?`);
  return value;
}
const unique = (xs: string[]) => [...new Set(xs)].sort((a, b) => a.localeCompare(b));
const sources = (crate: string) => walk(join(crates, crate, "src")).map((p) => withoutTests(read(p)));
const publicTypes = (texts: string[]) =>
  new Set(texts.flatMap((t) => [...t.matchAll(/^pub (?:struct|enum) (\w+)/gm)].map((m) => m[1]!)));
function implsOf(trait: string, texts: string[]) {
  const pub = publicTypes(texts);
  const re = new RegExp(`^impl(?:<[^>]*>)? ${trait}(?:<[^>]*>)? for (\\w+)`, "gm");
  return unique(texts.flatMap((t) => [...t.matchAll(re)].map((m) => m[1]!)).filter((n) => pub.has(n)));
}

/* ---------- The API surface ---------- */
/** The public methods of one type: `pub fn`s in its top-level `impl` blocks, which run until a `}` in column 0. */
function methodsOf(type: string, text: string): string[] {
  const names: string[] = [];
  let current = "";
  for (const line of text.split("\n")) {
    const opens = line.match(/^impl(?:<.*?>)?\s+(?:[\w:<>, ]+\s+for\s+)?(\w+)/);
    if (opens) current = opens[1]!;
    else if (line.startsWith("}")) current = "";
    else if (current === type) {
      // The whole name, capitals too: `tensor_mT` is not `tensor_m`.
      const m = line.match(/^ {4}pub (?:(?:const|async|unsafe) )*fn (\w+)/);
      if (m) names.push(m[1]!);
    }
  }
  return names;
}
const apiText = withoutTests(read(join(crates, "ft-api/src/lib.rs")));
/** Methods on `FrankenTorchSession`: the page calls these "session methods", so `Tensor`'s own don't count. */
export const apiMethods = need(unique(methodsOf("FrankenTorchSession", apiText)), "public session methods", 2000);
export const tensorMethods = apiMethods.filter((n) => n.startsWith("tensor_"));
const nnTexts = sources("ft-nn");
export const modules = need(implsOf("Module", nnTexts), "nn modules", 80);
export const losses = need(unique(nnTexts.flatMap((t) => [...t.matchAll(/^pub struct (\w+Loss)\b/gm)].map((m) => m[1]!))), "loss modules", 10);
const optimTexts = sources("ft-optim");
export const optimizers = need(implsOf("Optimizer", optimTexts), "optimizers", 10);
export const schedulers = need(implsOf("LRScheduler", optimTexts), "LR schedulers", 10);
/** What the lookup lists, as names.json carries it to the page. The build counts the same list for the lookup's first sentence. */
export const lookupNames = { methods: apiMethods, modules, losses, optimizers, schedulers };
const dataTexts = sources("ft-data");
export const datasets = need(implsOf("Dataset", dataTexts), "datasets", 2);
export const samplers = need(unique(dataTexts.flatMap((t) => [...t.matchAll(/^pub struct (\w+Sampler)\b/gm)].map((m) => m[1]!))), "samplers", 3);
const dtypeBlock = read(join(crates, "ft-core/src/lib.rs")).match(/pub enum DType \{([^}]*)\}/);
export const dtypes = need((dtypeBlock?.[1] ?? "").split(",").map((s) => s.trim()).filter(Boolean), "dtypes", 8);
/** What ONNX export writes: the layer kinds of `OnnxLayerSpec` and the activations of `OnnxActivation`, from ft-serialize. */
const serializeText = withoutTests(read(join(crates, "ft-serialize/src/lib.rs")));
const variants = (name: string) =>
  [...(serializeText.match(new RegExp(`pub enum ${name} \\{([\\s\\S]*?)\\n\\}`))?.[1] ?? "").matchAll(/^ {4}(\w+)\b/gm)].map((m) => m[1]!);
const ONNX_NAMES: Record<string, string> = { Relu: "ReLU", Gelu: "GELU", Silu: "SiLU" };
export const onnxLayers = need(variants("OnnxLayerSpec").filter((v) => v !== "Activation"), "ONNX layer kinds", 2);
export const onnxActivations = need(variants("OnnxActivation").filter((v) => v !== "Identity").map((v) => ONNX_NAMES[v] ?? v), "ONNX activations", 3);

/* ---------- Tests and fuzzing ---------- */
const allRust = walk(crates);
/** `#[test]` attributes: the start of a line only, so a comment or doc that mentions one doesn't count as a test. */
const testCount = (text: string) => text.match(/^[ \t]*#\[test\]/gm)?.length ?? 0;
export const tests = allRust.reduce((n, p) => n + testCount(read(p)), 0);
const fuzzManifest = join(repoRoot, "fuzz/Cargo.toml");
export const fuzzTargets = existsSync(fuzzManifest) ? (read(fuzzManifest).match(/^\[\[bin\]\]/gm)?.length ?? 0) : 0;
need(Array(fuzzTargets).fill(0), "fuzz targets", 20);

/* ---------- The crates ---------- */
export type Unsafe = "forbid" | "deny" | "allow";
export interface Crate {
  dir: string;
  package: string;
  version: string;
  lines: number;
  tests: number;
  unsafe: Unsafe;
  /** Local `#[allow(unsafe_code, …)]` (or `expect`) attributes in the crate's sources, tests left out. */
  allows: number;
  /** What the crate is for, in a few words. */
  role: string;
  /** Workspace crates it depends on directly, from its `[dependencies]`. */
  deps: string[];
  /** The same, less any that another of its dependencies already brings in: the edges worth drawing. */
  uses: string[];
  /** 0 for a crate that depends on no other; otherwise one more than its highest dependency. */
  layer: number;
}
const ROLES: Record<string, string> = {
  "ft-core": "Tensor metadata, storage, dtypes and shape rules",
  "ft-dispatch": "Operator schemas and kernel routing",
  "ft-kernel-cpu": "CPU kernels, with SIMD",
  "ft-kernel-metal": "Apple GPU kernels, called directly",
  "ft-kernel-cuda": "CUDA driver gateway, loaded at runtime",
  "ft-autograd": "The tape and the backward engine",
  "ft-device": "Device ids and guards",
  "ft-serialize": "State dicts, safetensors, checkpoints",
  "ft-api": "The session: every public op",
  "ft-conformance": "Tests against a live PyTorch",
  "ft-runtime": "The evidence ledger",
  "ft-nn": "Modules and losses",
  "ft-optim": "Optimizers and schedulers",
  "ft-data": "Datasets, samplers, DataLoader",
};
/**
 * Checked against crates.io on 2026-12-06, by each crate's package name: the `frankentorch-*` packages,
 * and ft-kernel-metal under its own name. (ft-core and ft-kernel-cpu there are older releases of what are
 * now frankentorch-core and frankentorch-kernel-cpu.)
 */
export const published: Record<string, string> = {
  "frankentorch-api": "0.1.0",
  "frankentorch-autograd": "0.1.0",
  "frankentorch-core": "0.1.0",
  "frankentorch-dispatch": "0.1.0",
  "frankentorch-kernel-cpu": "0.1.1",
  "frankentorch-runtime": "0.1.0",
  "ft-kernel-metal": "0.1.0",
};
const workspace = read(join(repoRoot, "Cargo.toml"));
const memberBlock = workspace.match(/members = \[([^\]]*)\]/)?.[1] ?? "";
const members = need([...memberBlock.matchAll(/"crates\/([\w-]+)"/g)].map((m) => m[1]!), "workspace crates", 10);
/** Workspace crates named in a manifest's `[dependencies]` table (dev and build dependencies left out). */
function depsOf(manifest: string): string[] {
  const table = manifest.match(/^\[dependencies\][ \t]*\n([\s\S]*?)(?=^\[|(?![\s\S]))/m)?.[1] ?? "";
  return [...table.matchAll(/^([\w-]+)\s*=/gm)].map((m) => m[1]!).filter((k) => members.includes(k));
}
const crateDeps = new Map(members.map((dir) => [dir, depsOf(read(join(crates, dir, "Cargo.toml")))]));
const below = (dir: string, seen = new Set<string>()): Set<string> => {
  for (const d of crateDeps.get(dir) ?? []) if (!seen.has(d)) below(d, seen.add(d));
  return seen;
};
const layerOf = (dir: string): number => Math.max(-1, ...(crateDeps.get(dir) ?? []).map(layerOf)) + 1;
export const crateFacts: Crate[] = members.map((dir) => {
  const manifest = read(join(crates, dir, "Cargo.toml"));
  const pkg = manifest.match(/^name = "([^"]+)"/m)?.[1] ?? dir;
  const version = manifest.match(/^version = "([^"]+)"/m)?.[1] ?? workspace.match(/^version = "([^"]+)"/m)?.[1] ?? "0.1.0";
  const files = walk(join(crates, dir));
  const head = read(join(crates, dir, "src/lib.rs")).split("\n").slice(0, 40).join("\n");
  const unsafe: Unsafe = /^#!\[forbid\(unsafe_code\)\]/m.test(head) ? "forbid" : /^#!\[deny\(unsafe_code\)\]/m.test(head) ? "deny" : "allow";
  const srcFiles = walk(join(crates, dir, "src"));
  return {
    dir,
    package: pkg,
    version,
    lines: files.reduce((n, p) => n + lines(read(p)), 0),
    tests: files.reduce((n, p) => n + testCount(read(p)), 0),
    unsafe,
    allows: srcFiles.reduce((n, p) => n + (withoutTests(read(p)).match(/^\s*#!?\[(?:allow|expect)\([^)]*\bunsafe_code\b/gm)?.length ?? 0), 0),
    role: ROLES[dir] ?? (() => { throw Error(`facts: no role written for crates/${dir}; add one to ROLES`); })(),
    deps: crateDeps.get(dir)!,
    // An edge to d is implied when another direct dependency already reaches d.
    uses: crateDeps.get(dir)!.filter((d) => !crateDeps.get(dir)!.some((e) => e !== d && below(e).has(d))),
    layer: layerOf(dir),
  };
});
export const forbidCount = crateFacts.filter((c) => c.unsafe === "forbid").length;
/**
 * The crates that don't forbid unsafe code, and what each one needs it for. The home page and the
 * safety chapter describe exactly these, so the build stops if the set changes in either direction.
 */
const UNSAFE_USES: Record<string, string> = { "ft-kernel-cpu": "the CPU kernels", "ft-kernel-metal": "Metal", "ft-kernel-cuda": "the CUDA gateway" };
const allowing = crateFacts.filter((c) => c.unsafe !== "forbid").map((c) => c.dir);
if (allowing.sort().join() !== Object.keys(UNSAFE_USES).sort().join())
  throw Error(`facts: the crates that allow unsafe code are now ${allowing.join(", ")}; update UNSAFE_USES and the safety chapter`);
export const unsafeUses = Object.values(UNSAFE_USES);
/**
 * The kernel crates: the hardware edge. The page says there is no unsafe code outside them, so the build
 * stops if a crate that isn't a kernel crate ever stops forbidding it.
 */
export const kernelCrates = crateFacts.filter((c) => c.dir.startsWith("ft-kernel-")).map((c) => c.dir);
const unsafeOutsideKernels = crateFacts.filter((c) => c.unsafe !== "forbid" && !kernelCrates.includes(c.dir)).map((c) => c.dir);
if (unsafeOutsideKernels.length) throw Error(`facts: ${unsafeOutsideKernels.join(", ")} allow unsafe code outside the kernels; the page says none do`);
export const numberWord = (n: number) => ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][n] ?? String(n);
export const andList = (xs: string[]) => (xs.length < 3 ? xs.join(" and ") : `${xs.slice(0, -1).join(", ")} and ${xs.at(-1)}`);

/* ---------- History ---------- */
function git(args: string[]) {
  const run = Bun.spawnSync(["git", "-C", repoRoot, ...args]);
  return run.success ? run.stdout.toString().trim() : "";
}
export const head = git(["rev-parse", "--short=8", "HEAD"]);

export const fmt = (n: number) => n.toLocaleString("en-US");

/* ---------- Families, for the inventory ---------- */
const family = (test: (name: string) => boolean) => apiMethods.filter(test).length;
export const fftMethods = family((n) => /(^|_)i?r?fft|fftn|fftshift|hfft|fftfreq/.test(n));
export const linalgMethods = family((n) => n.includes("linalg_"));
export const specialMethods = family((n) => n.includes("special_"));
