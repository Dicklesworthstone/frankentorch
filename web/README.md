# frankentorch.com

The site for FrankenTorch. The home page makes the case in seven chapters: the API, the lab (real data, trained in the visitor's tab), deterministic autograd, parity with PyTorch, the safety guards, measured speed, and getting started. `/start/` is a guide from an empty `Cargo.toml` to a trained, saved model.

Each figure is tagged with where its numbers come from. "Runs in your browser" figures compute in the visitor's tab: the trainer, the lab, the tape, the casebook and the in-place check call the real FrankenTorch crates, compiled to WebAssembly and run in a Web Worker, and the API lookup searches the names the build read from the source. "Worked example" figures compute a small illustration in JavaScript, and "From the record" figures quote benchmark runs and commits from the repository. Every count (methods, modules, tests, lines, crates that forbid `unsafe`) is read from the repository when the site is built. The Rust programs shown with their output are complete examples in `engine/examples/`, compiled and run by `bun run examples`; the output under each one is what it printed, and the build stops if an example changed after its output was recorded. The two short snippets that pick an execution mode are not compiled.

## Build and preview

Run these commands in `web/` with Bun and the repository's Rust toolchain installed.

```sh
bun install --frozen-lockfile
bun run engine      # the crates → engine/dist/ft-web.wasm (wasm32-wasip1)
bun run examples    # compile and run engine/examples/*.rs, keep their output
bun run build       # write out/, then check it
bun run dev         # serve out/ through the Worker with wrangler
```

`bun run engine` and `bun run examples` go through `rch` when it is installed. Run them again after the crates or an example change. The build stops if the engine is missing, or if an example's output is missing or older than the example.

`bun run build` runs the engine once in Bun to record what the page opens on: the hero's training run, the backward tape, the casebook, the in-place check, the lab's digit classifier (with its safetensors and ONNX files), both Newton runs, the filter lab's first run, the optimizer race on its first surface (with every surface's contours) and all fifteen LR schedules. It then writes the pages and runs `src/check.ts`, which fails if a page, link target or asset is missing, or if the engine disagreed with a recorded PyTorch value.

`bun run test` type-checks and runs `src/site.test.ts` against the engine: training is reproducible, strict and hardened tapes agree, the casebook matches PyTorch bit for bit, the digit classifier is reproducible and its files carry PyTorch's keys and the exact weights, and Newton with exact Hessians reaches the minimum. `bun run smoke [origin]` checks a running copy in Chrome, by default https://frankentorch.com: status codes, the www redirect, the engine's headers, which files browsers may keep, and in the page that retraining reproduces the recorded fingerprint, both execution modes agree, fresh casebook draws match PyTorch, the lab reads a digit and retrains to the build's exact weights, a click on the Newton surface runs it from there, the filter lab learns a kernel, a tap races all fifteen optimizers, the schedules are stepped again at a new period, each family tile lists as many methods as it shows, the header marks every chapter as it is read, no figure fails to start, no code box scrolls vertically, and no page logs an error.

## The lab

The digit classifier trains on the UCI "Optical Recognition of Handwritten Digits" set by E. Alpaydin and C. Kaynak ([UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), CC BY 4.0), kept unchanged in `data/optdigits/`: 3,823 training digits from 30 writers and 1,797 test digits from 13 others, each an 8 × 8 grid of counts from 0 to 16. The page credits it under the figure.

The network is PyTorch's `Sequential(Linear(64, 32), ReLU(), Linear(32, 10))`, trained with Adam for 200 full-batch steps, so its weights are the same bits in the build and in every browser. The page says PyTorch reads every test digit as FrankenTorch does. `tools/check_pytorch.py` is what checked that: it loads the built `.safetensors` into PyTorch, runs all 1,797 test digits and compares every answer with the engine's, then runs the `.onnx` file in onnxruntime and compares its logits with PyTorch's.

```sh
bun run build
uv run --with torch --with safetensors --with onnxruntime python tools/check_pytorch.py
```

The result is recorded in `PYTORCH_CHECK` in `src/labs.ts`, with the fingerprint of the weights it checked. If the weights change, the build stops until the check is run again and the record updated.

The optimizer race gives each optimizer the step size that did best for it on each surface in a sweep of 14 step sizes from 0.0001 to 2, run by the same engine from each surface's default start. They are kept in `RACERS` in `src/labs.ts`.

## Layout

| Path | Holds |
| --- | --- |
| `engine/` | A small crate that exposes the engine to the page (`src/main.rs`), the examples the pages show, and their output |
| `src/facts.ts` | Counts read from the workspace at build time; the build stops if one falls below its floor |
| `src/home.ts`, `src/chapters/` | The home page: the hero (the trainer), the overview (`overview.ts`: one card per chapter, and the crate stack drawn from each `Cargo.toml`), then one module per chapter |
| `src/treemap.ts` | The session's methods sorted into families, and the squarified layout of the map that opens the lookup |
| `src/stamp.ts` | Which state of the crates the engine and the examples were built from, so the build can warn when they are stale |
| `src/guide.ts` | `/start/` and the 404 page |
| `src/figures/` | One module per interactive figure, loaded when it nears the screen |
| `src/client/` | The page's entry point, the engine worker and its handle |
| `src/wasi.ts` | The WASI shim that runs the engine, in the worker and in the build |
| `src/datasets.ts`, `src/casebook.ts` | Training inputs and the parity cases, shared by the build, the page and the tests |
| `src/labs.ts`, `src/digits.ts`, `src/mascot.ts` | The lab's settings, requests and drawings (shared), and the loaders for the handwriting and the filter lab's mascot (build only) |
| `data/optdigits/` | The UCI handwritten digits, as published |
| `data/mascot/` | The mascot's face from `frankentorch_illustration.webp` at the repository root, 64 × 64 grey levels, for the filter lab |
| `tools/check_pytorch.py` | Checks the lab's files in real PyTorch and onnxruntime |
| `static/` | Stylesheets, the script every page shares, and the icon |
| `worker.js`, `wrangler.jsonc` | The Cloudflare Worker that serves `out/`: the www redirect, the engine's content type, and year-long caching for the content-hashed files under `/assets/` (scripts, data, the engine and the fonts) |

The training points are generated once, at build time, and shipped as JSON. JavaScript engines may round `Math.sin` differently in the last bit, and a different input bit is a different run, so the browser never generates them itself. That is what lets a visitor's run reproduce the fingerprint the build recorded.

## Share images

Each page has two, drawn in Chrome by `src/stills.ts` into `media/share/`: `<page>-og.jpg` (1200 × 630, for Open Graph: LinkedIn, Slack, iMessage and the rest) and `<page>-x.jpg` (1200 × 600, for X). The home page's shows the field from the recorded training run; the guide's shows the training example and what it printed. The page tags carry each file's hash, so a redrawn image gets a new address, and `src/check.ts` fails if an image is missing or not the size its tags declare. Redraw them after the opening run or the training example changes:

```sh
bun run build && bun run stills && bun run build
```

## Publish

`bun run deploy` rebuilds the site and publishes it to the Worker in `wrangler.jsonc`, which serves frankentorch.com and redirects www to it with a 308. Run `bun run smoke` afterwards.
