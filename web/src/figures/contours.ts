/**
 * A surface the engine computed, drawn as a contour map: shared by the Newton figure and the optimizer race.
 */
const num = (v: number | string) => (typeof v === "number" ? v : Number(v));

const BANDS = 16;
/**
 * The map's colours as 32-bit pixels, by band: the valley glowing and the slopes dark. Every value a band
 * byte can hold has one; the last entry is the line between bands. The bytes are the ones writing each
 * channel of each pixel would give.
 */
const COLOURS = (() => {
  const glow = [126, 98, 236], deep = [9, 8, 20];
  const bytes = new Uint8ClampedArray(257 * 4);
  for (let b = 0; b < 257; b++) {
    const t = (b / (BANDS - 1)) ** 0.7;
    for (let k = 0; k < 3; k++) bytes[b * 4 + k] = b === 256 ? 150 : glow[k]! + (deep[k]! - glow[k]!) * t;
    bytes[b * 4 + 3] = 255;
  }
  return new Uint32Array(bytes.buffer);
})();
const LINE = 256;

/**
 * The surface as a contour map: log f in 16 bands, with a thin line wherever the band changes. The
 * engine's grid is interpolated to every pixel of `img`. Returns `more(until)`, which works a row at a
 * time until that moment and says whether any are left. The interpolation is the one written out per
 * pixel, term for term, with the parts shared by a column or by a grid row worked out once.
 */
export function contours(field: (number | string)[], n: number, img: ImageData) {
  const { width: W, height: H } = img;
  const values = new Float64Array(field.length);
  let lo = Infinity, hi = -Infinity;
  for (let k = 0; k < field.length; k++) {
    const v = (values[k] = Math.log10(num(field[k]!) + 1e-4));
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  const span = hi - lo || 1;
  const c0 = new Float64Array(W), c1 = new Float64Array(W), fx = new Float64Array(W);
  for (let x = 0; x < W; x++) {
    const gx = (x / (W - 1)) * (n - 1);
    c0[x] = Math.floor(gx);
    c1[x] = Math.min(n - 1, c0[x]! + 1);
    fx[x] = gx - c0[x]!;
  }
  // The grid rows above and below the pixel row, interpolated across: the same for every pixel row between them.
  const above = new Float64Array(W), below = new Float64Array(W);
  let row = NaN;
  const band = new Uint8Array(W * H);
  const px = new Uint32Array(img.data.buffer);
  // A row is coloured once the row under it has its bands.
  const colour = (y: number) => {
    for (let x = 0, i = y * W; x < W; x++, i++) {
      const b = band[i]!;
      px[i] = COLOURS[(x < W - 1 && band[i + 1] !== b) || (y < H - 1 && band[i + W] !== b) ? LINE : b]!;
    }
  };
  let y = 0;
  return (until: number) => {
    do {
      if (y < H) {
        const gy = (y / (H - 1)) * (n - 1);
        const r0 = Math.floor(gy), r1 = Math.min(n - 1, r0 + 1), fy = gy - r0, fy1 = 1 - fy;
        if (r0 !== row) {
          row = r0;
          for (let x = 0; x < W; x++) {
            const a = c0[x]!, b = c1[x]!, f = fx[x]!, f1 = 1 - f;
            above[x] = values[r0 * n + a]! * f1 + values[r0 * n + b]! * f;
            below[x] = values[r1 * n + a]! * f1 + values[r1 * n + b]! * f;
          }
        }
        for (let x = 0, i = y * W; x < W; x++, i++) {
          const v = above[x]! * fy1 + below[x]! * fy;
          band[i] = Math.min(BANDS - 1, Math.floor(((v - lo) / span) * BANDS));
        }
      }
      if (y > 0) colour(y - 1);
      y++;
    } while (y <= H && performance.now() < until);
    return y <= H;
  };
}
