/**
 * Where the session's methods are: each name sorted into a family by the words in it, and the families
 * laid out as a squarified treemap at build time. A method goes to the first family whose pattern matches.
 */
export interface Family {
  label: string;
  /** A short name for the family, used only to keep the rules readable. */
  query: string;
  test: RegExp;
}

export const FAMILIES: Family[] = [
  { label: "Losses", query: "loss", test: /_loss($|_)|cross_entropy|nll|kl_div|hinge|triplet|ctc|margin_ranking|cosine_embedding/ },
  { label: "Autograd", query: "grad", test: /grad|backward|jvp|vjp|hvp|jacobian|hessian|checkpoint|detach|requires/ },
  { label: "Training and modules", query: "module", test: /module|forward|hook|^lr|optimizer|scheduler|ema|accuracy|batch_size|evidence|apply|state_dict|parameters|autocast|function|clip_grad/ },
  { label: "Vision and attention", query: "box", test: /box|nms|iou|crop|jitter|cutmix|cutout|mixup|rotary|alibi|attention|ball_query|drop_path|dropblock|patch|image|resize/ },
  { label: "Linear algebra", query: "linalg", test: /linalg|cholesky|svd|eig|qr|lstsq|solve|inverse|pinv|det$|matrix|matmul|mm$|bmm|addmm|addmv|dot|outer|kron|tensordot|einsum|triangular|frobenius|nuclear|renorm|euclidean_norm|^norm$|_norm_/ },
  { label: "FFT and windows", query: "fft", test: /fft|stft|window|hann|hamming|bartlett|blackman|kaiser/ },
  { label: "Special functions", query: "special", test: /special|gamma|erf|bessel|zeta|xlog|i0|i1|sinc|logit|ndtr|entr/ },
  { label: "Convolution and pooling", query: "conv", test: /conv|pool|unfold|fold|upsample|interpolate|pixel_|grid_sample|affine_grid/ },
  { label: "Normalization", query: "norm", test: /(batch|layer|group|instance|rms|local_response)_?norm|normalize|weight_norm|spectral_norm/ },
  { label: "Activations", query: "relu", test: /relu|gelu|silu|swish|sigmoid|tanh|softmax|softmin|softplus|softsign|elu|mish|hardswish|hardsigmoid|glu|threshold|shrink/ },
  { label: "Random and init", query: "rand", test: /rand|normal|bernoulli|multinomial|uniform|poisson|dropout|init|seed|kaiming|xavier|orthogonal|cauchy|beta|binomial|chi2|dirichlet|geometric|gumbel|laplace|exponential|weibull|calculate_(gain|fan)/ },
  { label: "Sparse and quantized", query: "sparse", test: /sparse|quant|qint|quint|packed|csr|coo/ },
  { label: "Reductions and statistics", query: "sum", test: /sum|mean|prod|max|min|std|var|median|mode|cum|all|any|argm|count|topk|sort|kthvalue|unique|hist|bincount|bucketize|cov|corrcoef|stats|quantile/ },
  { label: "Comparisons and checks", query: "equal", test: /equal|greater|less|close|^eq|^ne$|^gt|^lt|^ge|^le|^is_|^has_|assert|same|isin|nextafter/ },
  { label: "Indexing", query: "index", test: /index|gather|scatter|take|put|mask|select|slice|narrow|where|nonzero|embedding|one_hot|tril|triu|diag|combinations/ },
  { label: "Shape and layout", query: "reshape", test: /reshape|view|permute|transpose|squeeze|expand|flatten|cat|stack|split|chunk|repeat|tile|flip|roll|pad|contiguous|unbind|movedim|broadcast|swap|rot90|meshgrid|_t$|stride|atleast/ },
  { label: "Tensor info and devices", query: "device", test: /device|cpu|cuda|metal|size|dim|shape|numel|element_size|item|data|storage|guard|values|scalar|f64|f32/ },
  { label: "Creation and dtypes", query: "zeros", test: /zeros|ones|full|arange|linspace|logspace|eye|empty|like|variable|from|^to_|_to_|float|half|double|bfloat|int|bool|long|complex|real|imag|clone|copy|dtype/ },
  { label: "Elementwise math", query: "add", test: /add|sub|mul|div|pow|exp|log|sqrt|cbrt|cube|abs|neg|positive|sin|cos|tan|floor|ceil|round|clamp|clip|sign|remainder|fmod|lerp|hypot|reciprocal|square|nan|inf|finite|logical|bitwise|not|trunc|frac|fix|gcd|lcm|deg2rad|rad2deg|conj|angle|diff|cross|dist|trapezoid|heaviside|copysign/ },
];

export const OTHER = "Everything else";

/** The family a session method belongs to. The page's map and its lookup both use this. */
export function familyOf(name: string): string {
  // `cube_tensor` and `functional_relu` are cube and relu: the prefix and the suffix only say how it's called.
  const bare = name.replace(/^(tensor_|functional_)/, "").replace(/_tensors?$/, "");
  return FAMILIES.find((g) => g.test.test(bare))?.label ?? OTHER;
}

export function families(names: string[]) {
  const counts = new Map<string, number>();
  for (const name of names) {
    const f = familyOf(name);
    counts.set(f, (counts.get(f) ?? 0) + 1);
  }
  return [...counts].map(([label, n]) => ({ label, n })).sort((a, b) => b.n - a.n);
}

export interface Tile {
  x: number;
  y: number;
  w: number;
  h: number;
  i: number;
}

/** Squarified treemap (Bruls, Huizing and van Wijk) of `sizes`, sorted largest first, into a w × h box. */
export function squarify(sizes: number[], w: number, h: number): Tile[] {
  const total = sizes.reduce((a, b) => a + b, 0);
  const scale = (w * h) / total;
  const areas = sizes.map((s) => s * scale);
  const tiles: Tile[] = [];
  let x = 0, y = 0, cw = w, ch = h;
  let row: number[] = [];
  const worst = (r: number[], side: number) => {
    const sum = r.reduce((a, b) => a + b, 0);
    const max = Math.max(...r), min = Math.min(...r);
    return Math.max((side * side * max) / (sum * sum), (sum * sum) / (side * side * min));
  };
  const lay = (r: number[], start: number) => {
    const sum = r.reduce((a, b) => a + b, 0);
    if (cw >= ch) {
      const rw = sum / ch;
      let yy = y;
      r.forEach((a, k) => {
        tiles.push({ x, y: yy, w: rw, h: a / rw, i: start + k });
        yy += a / rw;
      });
      x += rw;
      cw -= rw;
    } else {
      const rh = sum / cw;
      let xx = x;
      r.forEach((a, k) => {
        tiles.push({ x: xx, y, w: a / rh, h: rh, i: start + k });
        xx += a / rh;
      });
      y += rh;
      ch -= rh;
    }
  };
  let start = 0;
  for (let k = 0; k < areas.length; k++) {
    const a = areas[k]!;
    const side = Math.min(cw, ch);
    if (!row.length || worst([...row, a], side) <= worst(row, side)) row.push(a);
    else {
      lay(row, start);
      start = k;
      row = [a];
    }
  }
  if (row.length) lay(row, start);
  return tiles;
}
