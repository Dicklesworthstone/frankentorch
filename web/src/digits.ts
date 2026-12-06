/**
 * Real handwriting for the lab: "Optical Recognition of Handwritten Digits" (E. Alpaydin and C. Kaynak,
 * UCI Machine Learning Repository, CC BY 4.0), in data/optdigits/. Each digit was written on a form,
 * scanned at 32 × 32, and counted in 4 × 4 blocks into an 8 × 8 grid of values from 0 to 16. A drawing
 * on the page is counted the same way.
 *
 * The training set comes from 30 writers and the test set from 13 others, so the test accuracy is on
 * handwriting the network has never seen. Build-time only: it reads the files.
 */
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import type { Digits } from "./labs";

export const SOURCE = {
  title: "Optical Recognition of Handwritten Digits",
  authors: "E. Alpaydin and C. Kaynak",
  where: "UCI Machine Learning Repository",
  url: "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits",
  license: "CC BY 4.0",
};

const dir = resolve(import.meta.dir, "../data/optdigits");

function parse(file: string): Digits {
  const x: number[] = [];
  const y: number[] = [];
  for (const line of readFileSync(join(dir, file), "utf8").split("\n")) {
    if (!line.trim()) continue;
    const v = line.split(",").map(Number);
    if (v.length !== 65 || v.some((n) => !Number.isInteger(n) || n < 0 || n > 16)) throw Error(`digits: a bad row in ${file}`);
    x.push(...v.slice(0, 64));
    y.push(v[64]!);
  }
  return { x, y };
}

/** The whole training set (3,823 digits) and the whole test set (1,797). */
export const load = (): { train: Digits; test: Digits } => ({ train: parse("optdigits.tra"), test: parse("optdigits.tes") });
