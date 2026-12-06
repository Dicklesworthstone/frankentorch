"""Check the lab's network in real PyTorch and onnxruntime, after `bun run build`.

    uv run --with torch --with safetensors --with onnxruntime python tools/check_pytorch.py

Loads the last build's out/assets/frankentorch-digits-*.safetensors into torch.nn.Sequential the way the page's
snippet does, runs all 1,797 test digits, and compares every answer with the engine's. Then runs
the ONNX file in onnxruntime and compares its logits with PyTorch's. Prints what to record in
PYTORCH_CHECK (src/labs.ts) and exits 1 if anything disagrees.
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import safetensors
import torch
from safetensors.torch import load_file

web = Path(__file__).resolve().parent.parent
assets = web / "out" / "assets"


def one(pattern: str) -> str:
    # out/ keeps the files of earlier builds, so a changed network leaves several: the newest is the one the
    # last build wrote (it rewrites its files even when they haven't changed).
    found = glob.glob(str(assets / pattern))
    if not found:
        sys.exit(f"no {pattern} in {assets}: run `bun run build` first")
    newest = max(found, key=lambda p: Path(p).stat().st_mtime_ns)
    print(f"using {Path(newest).name}")
    return newest


lab = json.loads(Path(one("lab-*.json")).read_text())
rows = [list(map(int, line.split(","))) for line in (web / "data/optdigits/optdigits.tes").read_text().splitlines() if line.strip()]
pixels = torch.tensor([r[:64] for r in rows], dtype=torch.float64) / 16
truth = [r[64] for r in rows]

model = torch.nn.Sequential(torch.nn.Linear(64, lab["hidden"]), torch.nn.ReLU(), torch.nn.Linear(lab["hidden"], 10)).double()
model.load_state_dict(load_file(one("frankentorch-digits-*.safetensors")))
with torch.no_grad():
    logits = model(pixels)
answers = logits.argmax(1).tolist()
agree = sum(a == b for a, b in zip(answers, lab["predicted"]))
accuracy = sum(a == t for a, t in zip(answers, truth)) / len(truth)

session = ort.InferenceSession(one("frankentorch-digits-*.onnx"))
onnx_logits = session.run(None, {session.get_inputs()[0].name: pixels.numpy()})[0]
gap = float(np.abs(onnx_logits - logits.numpy()).max())
onnx_agree = sum(a == b for a, b in zip(onnx_logits.argmax(1).tolist(), lab["predicted"]))

print(f"weights {lab['fingerprint']}: torch {torch.__version__}, onnxruntime {ort.__version__}, safetensors {safetensors.__version__}")
print(f"PyTorch agrees with the engine on {agree} of {len(truth)} test digits ({accuracy:.2%} correct)")
print(f"onnxruntime agrees on {onnx_agree}; largest logit gap from PyTorch {gap:.1e}")
ok = agree == onnx_agree == len(truth) and gap < 1e-9
print("ok" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
