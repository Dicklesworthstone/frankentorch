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

// A short pattern that could turn up inside a longer word is held to the word's edges in the snake_case
// name, `(^|_)` and `($|_)`, or spelled out further (`quantiz`): otherwise `eig` finds "weight", `qr`
// "sqrt", `hann` "channel", `quant` "quantile", `ema` "remainder", `init` "isfinite", `^ge` "get_…",
// `cat` "replication", `renorm` "prenorm_residual", `dim` "cosine_sim_dim" and `equal` "chunk_equal".
// No lookbehind: the page's lookup runs these too, and older Safari can't parse it.
export const FAMILIES: Family[] = [
  { label: "Losses", query: "loss", test: /_loss($|_)|^bce|cross_entropy|nll|kl_div|hinge|triplet|ctc|margin_ranking|cosine_embedding/ },
  { label: "Autograd", query: "grad", test: /grad|backward|jvp|vjp|hvp|vhp|jacobian|hessian|checkpoint|detach|requires|inference|detect_anomaly/ },
  // Ahead of training's `apply` and `forward`, which would take `apply_rotary_pos_emb` and `multi_head_attention_forward`.
  { label: "Vision and attention", query: "box", test: /box|nms|iou|(^|_)roi_|anchor|crop|jitter|cutmix|cutout|mixup|rotary|(^|_)rope($|_)|alibi|attention|relative_position|kv_cache|squeeze_excitation|(^|_)se_block|window_(partition|reverse)|ball_query|knn|farthest_point|group_points|drop_path|stochastic_depth|dropblock|patch|image|resize|grayscale/ },
  { label: "Training and modules", query: "module", test: /module|forward|hook|(^|_)lr($|_)|optimizer|scheduler|(^|_)ema($|_)|accuracy|^(precision|recall|f1_score)$|batch_size|evidence|apply|state_dict|parameters|autocast|function|clip_grad/ },
  { label: "Linear algebra", query: "linalg", test: /linalg|cholesky|svd|(^|_)eig|(^|_)qr|geqrf|orgqr|ormqr|lstsq|(^|_)solve|inverse|pinv|det$|matrix|matmul|mm$|bmm|addmm|addmv|dot|outer|kron|tensordot|einsum|triangular|^tri$|householder|lobpcg|lowrank|vander|toeplitz|^(inner|inv|mv|ger|trace|lu)($|_)|(^|_)(frobenius|nuclear|euclidean|infinity|inf|l1|max)_norm|(^|_)renorm|^norm($|_)/ },
  { label: "FFT and windows", query: "fft", test: /fft|stft|spectrogram|mfcc|(^|_)mel_|(^|_)hann|hamming|bartlett|blackman|kaiser/ },
  { label: "Special functions", query: "special", test: /special|gamma|erf|bessel_|zeta|xlog|i0|i1|sinc($|_)|logit|ndtr|entr|(^|_)psi($|_)/ },
  { label: "Convolution and pooling", query: "conv", test: /conv|pool|unfold|fold|upsample|interpolate|pixel_|grid_sample|affine_grid/ },
  { label: "Normalization", query: "norm", test: /(batch|layer|group|instance|rms|local_response|filter_response|power)_?norm|normalize|standardi[sz]|weight_norm|spectral_norm/ },
  { label: "Activations", query: "relu", test: /relu|gelu|silu|swish|sigmoid|(^|_|hard)tanh|softmax|softmin|softplus|softsign|elu|mish|hardswish|hardsigmoid|glu|threshold|shrink/ },
  { label: "Random and init", query: "rand", test: /rand|normal|bernoulli|multinomial|uniform|poisson|dropout|(^|_)init($|_)|seed|kaiming|xavier|orthogonal|cauchy|beta|binomial|chi2|dirichlet|geometric|gumbel|laplace|logistic|pareto|studentt|fishersnedecor|von_mises|exponential|weibull|calculate_(gain|fan)/ },
  { label: "Sparse and quantized", query: "sparse", test: /sparse|quantiz|qint|quint|int8|packed|csr|coo/ },
  // A name that starts clamp_, clip_, flatten_, squeeze_, assert_ or cartesian_ can hold `max`, `all` or `prod`
  // without being a reduction: clamp_max, flatten_all, assert_min_ndim, cartesian_prod.
  { label: "Reductions and statistics", query: "sum", test: /^(?!(clamp|clip|flatten|squeeze|assert|cartesian)_).*(sum|mean|(^|_|nan)prod($|_)|max|min|(^|_|nan)std($|_)|(^|_|nan)var($|_)|median|^mode($|_)|cum|(^|_)all($|_)|any|argm|count|topk|sort|kthvalue|unique|hist|bincount|bucketize|cov|corrcoef|stats|quantile|(^|_)ptp($|_))/ },
  { label: "Comparisons and checks", query: "equal", test: /^(array_|not_)?equal($|_)|greater|less|close|^(eq|ne|gt|lt|ge|le)($|_)|^is_|^is(in|nan|inf|finite|posinf|neginf|real)($|_)|^has_|assert|same|nextafter/ },
  { label: "Indexing", query: "index", test: /index|gather|scatter|take|(^|_)put($|_)|mask|select|slice|narrow|where|nonzero|embedding|one_hot|tril|triu|diag|combinations|cartesian/ },
  { label: "Shape and layout", query: "reshape", test: /reshape|view|permute|transpose|^(t|T|mT|H|mH|t_copy|adjoint|ravel)$|squeeze|expand|flatten|(^|_)cat($|_)|concat|stack|split|chunk|repeat|tile|flip|roll|pad|contiguous|unbind|movedim|moveaxis|channels_(first|last)|batch_dim|broadcast|swap|rot(ate)?(90|180|270)|meshgrid|_t$|stride|atleast|truncate_/ },
  { label: "Tensor info and devices", query: "device", test: /device|cpu|cuda|metal|size|^n?dim(ension)?$|shape|numel|nelement|num_elements|nbytes|element_size|item|data|^storage|storage_offset|guard|values|^scalar$|^(to|tolist)$/ },
  { label: "Creation and dtypes", query: "zeros", test: /zeros|ones|(^|new_)full|arange|(lin|log|geom)space|eye|empty|like|variable|from|^to_|^(1d|2d|fill_|zero_|polar)$|type_as|float(?!_power)|half|double|bfloat|(^|_)int($|_|\d)|bool|long|complex|real|imag|clone|copy($|_)|dtype/ },
  { label: "Elementwise math", query: "add", test: /add|sub|mul|div|pow|exp|log|sqrt|cbrt|cube|abs|neg|positive|sin|cos|tan|floor|ceil|round|clamp|clip|(^|_)sgn($|_)|sign|remainder|fmod|modf|scalbn|lerp|hypot|reciprocal|square|nan|inf|finite|logical|bitwise|not|trunc|frac|fix|gcd|lcm|deg_?(2|to_)rad|rad_?(2|to_)deg|conj|angle|diff|cross|dist|trapezoid|trapz|heaviside|copysign/ },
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
