/**
 * The filter lab's picture: FrankenTorch's mascot, from the project's own illustration
 * (frankentorch_illustration.webp at the repository root), cropped to the face, scaled to 64 × 64 and
 * turned to grey levels (Rec. 601 weights), kept in data/mascot/mascot-64.pgm. Build-time only: it reads the file.
 */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { Picture } from "./labs";

const file = resolve(import.meta.dir, "../data/mascot/mascot-64.pgm");

/** A binary PGM ("P5") with 8-bit grey levels. */
export function load(): Picture {
  const bytes = readFileSync(file);
  const head = bytes.subarray(0, 32).toString("latin1").match(/^P5\s+(\d+)\s+(\d+)\s+255\s/);
  if (!head) throw Error("mascot: data/mascot/mascot-64.pgm is not an 8-bit binary PGM");
  const width = Number(head[1]), height = Number(head[2]);
  const pixels = [...bytes.subarray(head[0].length, head[0].length + width * height)];
  if (pixels.length !== width * height) throw Error("mascot: the PGM is shorter than its size says");
  return { width, height, pixels };
}
