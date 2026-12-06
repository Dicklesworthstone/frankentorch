/**
 * Which state of the crates a build product came from: the committed trees of `crates/` and
 * `Cargo.lock`, plus a hash of any uncommitted changes to them. The engine and the examples record it
 * when they are built, and the site's build warns when the crates have moved on since.
 *
 * `bun src/stamp.ts <file>` writes the current stamp to <file> (engine/build.sh does this).
 */
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";

const repo = resolve(import.meta.dir, "../..");
const git = (...args: string[]) => {
  const run = Bun.spawnSync(["git", "-C", repo, ...args]);
  return run.success ? run.stdout.toString().trim() : "";
};

export function cratesStamp(): string {
  const tree = git("rev-parse", "HEAD:crates").slice(0, 12);
  const lock = git("rev-parse", "HEAD:Cargo.lock").slice(0, 12);
  const diff = git("diff", "HEAD", "--", "crates", "Cargo.lock");
  return `${tree || "unknown"}.${lock || "unknown"}${diff ? `+${Bun.hash(diff).toString(16)}` : ""}`;
}

if (import.meta.main) {
  const file = process.argv[2];
  if (!file) throw Error("usage: bun src/stamp.ts <file>");
  writeFileSync(file, `${cratesStamp()}\n`);
}
