"""Do shortened (Matryoshka) browser vectors still work?

EmbeddingGemma is trained so the first 512, 256 or 128 values, renormalized,
are usable embeddings. For each length, compare browser and reference vectors
and measure retrieval (nDCG@10, top-10 overlap with the full-length
reference ranking) for reference-only, browser-only and hybrid setups.
Uses the vectors saved by bench_browser.mjs and ref_embed.py.
Writes results/mrl.json.
"""
import json
from pathlib import Path

import numpy as np


def load_browser(d: Path, key: str) -> np.ndarray:
    v = np.fromfile(d / "browser" / f"{key}.f32", dtype=np.float32).reshape(-1, 768)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def load_ref(d: Path, key: str) -> np.ndarray:
    return np.load(d / "ref" / f"{key}.npy")


def ndcg_recall(q, D, qids, dids, qrels, k=10):
    top = np.argsort(-(q @ D.T), axis=1)[:, :k]
    nd, rc = [], []
    for i, qid in enumerate(qids):
        rel = qrels.get(qid, {})
        if not rel:
            continue
        got = [dids[j] for j in top[i]]
        dcg = sum(rel.get(g, 0) / np.log2(r + 2) for r, g in enumerate(got))
        idcg = sum(v / np.log2(r + 2) for r, v in enumerate(sorted(rel.values(), reverse=True)[:k]))
        nd.append(dcg / idcg if idcg else 0.0)
        rc.append(len(set(got) & set(rel)) / len(rel))
    return float(np.mean(nd)), float(np.mean(rc)), top


DIMS = [768, 512, 256, 128]
out = {}
for name in ("scifact", "nfcorpus"):
    d = Path("data") / name
    qrels = json.loads((d / "qrels.json").read_text())
    qids = json.loads((d / "browser" / "queries__retrieval-query.ids.json").read_text())
    dids = json.loads((d / "browser" / "docs__retrieval-document.ids.json").read_text())
    full = {
        "Rq": load_ref(d, "queries__query"), "Rd": load_ref(d, "docs__document"),
        "Bq": load_browser(d, "queries__retrieval-query"), "Bd": load_browser(d, "docs__retrieval-document"),
    }
    _, _, base_top = ndcg_recall(full["Rq"], full["Rd"], qids, dids, qrels)
    out[name] = {}
    for k in DIMS:
        v = {key: m[:, :k] / np.linalg.norm(m[:, :k], axis=1, keepdims=True) for key, m in full.items()}
        row = {
            "cos_query_mean": float(np.mean(np.sum(v["Bq"] * v["Rq"], 1))),
            "cos_doc_mean": float(np.mean(np.sum(v["Bd"] * v["Rd"], 1))),
            "cos_doc_min": float(np.min(np.sum(v["Bd"] * v["Rd"], 1))),
        }
        for label, (q, D) in {"reference": ("Rq", "Rd"), "browser": ("Bq", "Bd"), "hybrid": ("Bq", "Rd")}.items():
            nd, _, top = ndcg_recall(v[q], v[D], qids, dids, qrels)
            row[f"ndcg10_{label}"] = nd
            row[f"overlap_vs_full_ref_{label}"] = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(base_top, top)]))
        out[name][k] = row

Path("results/mrl.json").write_text(json.dumps(out, indent=1))
for name, rows in out.items():
    print(f"\n{name}: dims | cos q / d (min d) | nDCG@10 ref, browser, hybrid | top10 overlap vs full ref: ref, browser, hybrid")
    for k, r in rows.items():
        print(f"  {k:4d} | {r['cos_query_mean']:.3f} / {r['cos_doc_mean']:.3f} ({r['cos_doc_min']:.3f}) | "
              f"{r['ndcg10_reference']:.3f} {r['ndcg10_browser']:.3f} {r['ndcg10_hybrid']:.3f} | "
              f"{r['overlap_vs_full_ref_reference']:.2f} {r['overlap_vs_full_ref_browser']:.2f} {r['overlap_vs_full_ref_hybrid']:.2f}")
