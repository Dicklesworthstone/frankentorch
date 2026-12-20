#!/usr/bin/env bash
set -euo pipefail

# End-to-end verification harness for FrankenOS UCR-38
# (frankentorch-fos-ucr-38-yi6): runs the exported public-interface consumer
# example in both nominal parity mode and intentional --failing-control mode.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

REV="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "=== UCR-38 E2E VERIFICATION (rev=${REV}) ==="

echo "--- [1/2] Nominal public-interface consumer run ---"
NOMINAL_OUT="$(cargo run --locked -p frankentorch-api --example ucr38_shared_inference_consumer)"
printf '%s\n' "$NOMINAL_OUT"

printf '%s\n' "$NOMINAL_OUT" | grep -q 'CASE\[g4_encoder_iso_vs_batched\]=PASS'
printf '%s\n' "$NOMINAL_OUT" | grep -q 'CASE\[key_isolation_authority_gen_route\]=PASS'
printf '%s\n' "$NOMINAL_OUT" | grep -q 'CASE\[g5_contiguous_vs_paged_parity\]=PASS'
printf '%s\n' "$NOMINAL_OUT" | grep -q 'CASE\[fenced_reuse_and_accounting\]=PASS'
printf '%s\n' "$NOMINAL_OUT" | grep -q 'LogicalRelease'
printf '%s\n' "$NOMINAL_OUT" | grep -q 'PhysicalReclaimReady'
printf '%s\n' "$NOMINAL_OUT" | grep -q 'PhysicalReuse'
printf '%s\n' "$NOMINAL_OUT" | grep -q 'COUNTS: passed=4 failed=0 unrun=0'

echo "--- [2/2] Intentional --failing-control negative control ---"
set +e
CTRL_OUT="$(cargo run --locked -p frankentorch-api --example ucr38_shared_inference_consumer -- --failing-control)"
CTRL_RC=$?
set -e
printf '%s\n' "$CTRL_OUT"

if [ "$CTRL_RC" -eq 0 ]; then
  echo "ERROR: --failing-control exited 0 instead of non-zero!" >&2
  exit 1
fi
printf '%s\n' "$CTRL_OUT" | grep -q 'FIRST_DIVERGENCE:'
printf '%s\n' "$CTRL_OUT" | grep -q 'COUNTS: passed=3 failed=1 unrun=0'

echo "UCR38_E2E_VERIFICATION_PASS (nominal=4/4, failing_control_exit=${CTRL_RC})"
