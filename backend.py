"""Does the same Chrome give the same vectors on every backend?

Compares SciFact runs made with bench_browser.mjs under different Chrome
settings against the main browser run (arm64, defaults) and the reference:
backend_default (same settings again), backend_gpu
(PassageEmbedder:AllowGpuExecution/true), backend_1thread (all priority
thread counts 1), backend_x86 (Chrome's x86_64 build under Rosetta 2 via
chrome-x86.sh). 300 queries with retrieval-query, the first 512 docs (128 for
x86) with retrieval-document. Writes results/backend.json.
"""
import json
from pathlib import Path

import numpy as np

d = Path("data/scifact")


def load(sub: str, key: str, n: int | None = None) -> np.ndarray:
    v = np.fromfile(d / sub / f"{key}.f32", dtype=np.float32).reshape(-1, 768)[:n]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def stats(a: np.ndarray, b: np.ndarray) -> dict:
    c = np.sum(a * b, axis=1)
    return {"mean": float(c.mean()), "min": float(c.min()), "identical_rows": int(np.sum(np.all(a == b, axis=1))), "n": len(c)}


ref_q = np.load(d / "ref" / "queries__query.npy")
ref_d_all = np.load(d / "ref" / "docs__document.npy")
main_q = load("browser", "queries__retrieval-query")

out = {}
for sub in ("backend_default", "backend_gpu", "backend_1thread", "backend_x86"):
    if not (d / sub / "docs__retrieval-document.f32").exists():
        continue
    q, D = load(sub, "queries__retrieval-query"), load(sub, "docs__retrieval-document")
    main_d, ref_d = load("browser", "docs__retrieval-document", len(D)), ref_d_all[: len(D)]
    mf = d / sub / "meta.json"
    meta = json.loads(mf.read_text()) if mf.exists() else {"runs": {}}
    out[sub] = {
        "vs_main_run": {"queries": stats(q, main_q), "docs": stats(D, main_d)},
        "vs_reference": {"queries": stats(q, ref_q), "docs": stats(D, ref_d)},
        "seconds": {k: round(v["ms"] / 1000, 1) for k, v in meta["runs"].items()},
    }

Path("results/backend.json").write_text(json.dumps(out, indent=1))
for sub, r in out.items():
    m, f = r["vs_main_run"], r["vs_reference"]
    print(f"{sub:16s} vs main run: q {m['queries']['mean']:.6f}/{m['queries']['min']:.6f} ({m['queries']['identical_rows']} identical)"
          f"  d {m['docs']['mean']:.6f}/{m['docs']['min']:.6f} ({m['docs']['identical_rows']} identical)"
          f" | vs ref: q {f['queries']['mean']:.4f} d {f['docs']['mean']:.4f} | {r['seconds']}")
