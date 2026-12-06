/**
 * `bun run examples`: compiles every Rust example the site shows (engine/examples/*.rs), runs each
 * natively, and keeps what it printed in engine/examples/out/, which the build renders under the
 * code. It also records a hash of each example's source, so the build stops if an example has no
 * output yet or has changed since its output was recorded, and the state of the crates, so the build
 * can warn when they have moved on since.
 */
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { tmpdir } from "node:os";
import { sourceHash } from "./code";
import { cratesStamp } from "./stamp";

const engine = resolve(import.meta.dir, "../engine");
const toolchain = readFileSync(join(engine, "../../rust-toolchain.toml"), "utf8").match(/channel\s*=\s*"([^"]+)"/)?.[1];
if (!toolchain) throw Error("No toolchain channel in rust-toolchain.toml");
const cargo = ["cargo", "build", "--manifest-path", join(engine, "Cargo.toml"), "--target-dir", join(engine, "target"), "--examples"];
const rch = Bun.spawnSync(["sh", "-c", "command -v rch"]).success;
const build = Bun.spawnSync(rch ? ["rch", "exec", "--", ...cargo] : cargo, {
  cwd: tmpdir(),
  env: { ...process.env, RUSTUP_TOOLCHAIN: toolchain },
  stdout: "inherit",
  stderr: "inherit",
});
if (!build.success) throw Error("The examples did not compile");

const out = join(engine, "examples/out");
mkdirSync(out, { recursive: true });
const sources: Record<string, string> = {};
for (const file of readdirSync(join(engine, "examples")).filter((f) => f.endsWith(".rs")).sort()) {
  const name = file.slice(0, -3);
  const run = Bun.spawnSync([join(engine, "target/debug/examples", name)]);
  if (!run.success) throw Error(`Example ${name} failed:\n${run.stderr.toString()}`);
  // Paths an example prints are this machine's; the page shows only the file's name.
  const text = run.stdout.toString().replace(/\S*\/(frankentorch-site-example\/)/g, "$1");
  writeFileSync(join(out, `${name}.txt`), text);
  sources[name] = sourceHash(readFileSync(join(engine, "examples", file), "utf8"));
  console.log(`${name}: ${text.trimEnd().split("\n").length} lines`);
}
writeFileSync(join(out, "sources.json"), `${JSON.stringify({ crates: cratesStamp(), examples: sources }, null, 2)}\n`);
