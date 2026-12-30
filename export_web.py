"""Export a trained checkpoint to web/model.js so the browser version can run it.

    python export_web.py                          # checkpoints/final.pt -> web/model.js
    python export_web.py --ckpt checkpoints/bc.pt --out web/model.js

The file defines window.FISH_MODEL = {arch, d, tensors: {name: {shape, data(base64 float32)}}}.
Loading it with a <script> tag (instead of fetch) means index.html also works when opened
straight from disk, not only from GitHub Pages or a local server.
"""
import argparse, base64, json

import numpy as np

from fish.model import load_net

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/final.pt")
    ap.add_argument("--out", default="web/model.js")
    args = ap.parse_args()
    net = load_net(args.ckpt)
    assert net.arch == "card", "the browser version implements the per-card (v2) encoder only"
    tensors = {}
    for name, t in net.state_dict().items():
        a = t.detach().cpu().numpy().astype("<f4")
        tensors[name] = {"shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode()}
    blob = {"arch": net.arch, "d": net.enc.d, "source": args.ckpt, "tensors": tensors}
    with open(args.out, "w") as f:
        f.write("window.FISH_MODEL = " + json.dumps(blob) + ";\n")
    n = sum(int(np.prod(v["shape"])) for v in tensors.values())
    print(f"wrote {args.out}: {n:,} parameters")
