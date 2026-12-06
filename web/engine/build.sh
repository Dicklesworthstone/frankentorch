#!/usr/bin/env bash
# Build the site's WebAssembly engine (a WASI preview1 command) into engine/dist/ft-web.wasm,
# where src/build.ts picks it up and content-hashes it.
#
#   TARGET_DIR=<dir>   cargo's target directory (default: engine/target)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
toolchain="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$here/../../rust-toolchain.toml")"
target="${TARGET_DIR:-$here/target}"
dist="$here/dist"
rustup target list --installed --toolchain "$toolchain" | grep -qx wasm32-wasip1 ||
  rustup target add wasm32-wasip1 --toolchain "$toolchain"
build=(cargo build --manifest-path "$here/Cargo.toml" --target-dir "$target" --release
  --target wasm32-wasip1 --bin ft-web)
if command -v rch >/dev/null 2>&1; then
  # The wasm target is installed on this machine, not on the rch workers. rch builds a project
  # outside its canonical root on the local lane, so the build runs from a neutral directory.
  (cd "${TMPDIR:-/tmp}" && RUSTUP_TOOLCHAIN="$toolchain" rch exec -- "${build[@]}")
else
  RUSTUP_TOOLCHAIN="$toolchain" "${build[@]}"
fi
mkdir -p "$dist"
cp "$target/wasm32-wasip1/release/ft-web.wasm" "$dist/ft-web.wasm"
# Which state of the crates this engine came from; `bun run build` warns when they have moved on.
bun "$here/../src/stamp.ts" "$dist/ft-web.stamp"
if command -v wasm-opt >/dev/null 2>&1; then
  wasm-opt -O3 --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext \
    --enable-mutable-globals "$dist/ft-web.wasm" -o "$dist/ft-web.wasm"
fi
ls -l "$dist/ft-web.wasm"
