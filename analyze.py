"""Compare Chrome SemanticEmbedder vectors with the reference model.

1. Per-text cosine between browser and reference vectors of the same string,
   for every (browser taskType, reference prompt) pair: shows which prompt
   each taskType maps to and how close the vectors are.
2. Retrieval quality (nDCG@10, Recall@10) when queries and documents come
   from the same side or from different sides (the hybrid client/server case).
3. Overlap of the top 10 results between browser-only and reference-only.
Writes results/<ds>.json and prints a summary.
"""
import json
import sys
from pathlib import Path

import numpy as np

DATASETS = sys.argv[1:] or ["scifact", "nfcorpus"]
Path("results").mkdir(exist_ok=True)


def load_browser(d: Path, key: str) -> np.ndarray:
    raw = np.fromfile(d / "browser" / f"{key}.f32", dtype=np.float32)
    n = len(json.loads((d / "browser" / f"{key}.ids.json").read_text()))
    v = raw.reshape(n, -1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def load_ref(d: Path, key: str) -> np.ndarray:
    return np.load(d / "ref" / f"{key}.npy")


def pct(x: np.ndarray) -> dict:
    return {"min": float(x.min()), "p1": float(np.percentile(x, 1)), "p50": float(np.median(x)), "mean": float(x.mean())}


def ndcg_recall(q: np.ndarray, D: np.ndarray, qids, dids, qrels, k=10):
    scores = q @ D.T
    top = np.argsort(-scores, axis=1)[:, :k]
    nd, rc = [], []
    for i, qid in enumerate(qids):
        rel = qrels.get(qid, {})
        if not rel:
            continue
        got = [dids[j] for j in top[i]]
        dcg = sum(rel.get(g, 0) / np.log2(r + 2) for r, g in enumerate(got))
        ideal = sorted(rel.values(), reverse=True)[:k]
        idcg = sum(v / np.log2(r + 2) for r, v in enumerate(ideal))
        nd.append(dcg / idcg if idcg else 0.0)
        rc.append(len(set(got) & set(rel)) / len(rel))
    return float(np.mean(nd)), float(np.mean(rc)), top


for name in DATASETS:
    d = Path("data") / name
    qrels = json.loads((d / "qrels.json").read_text())
    qids = json.loads((d / "browser" / "queries__none.ids.json").read_text())
    dids = json.loads((d / "browser" / "docs__retrieval-document.ids.json").read_text())
    bmeta = json.loads((d / "browser" / "meta.json").read_text())
    rmeta = json.loads((d / "ref" / "meta.json").read_text())
    res = {"dataset": name, "n_queries": len(qids), "n_docs": len(dids), "browser": bmeta, "reference": rmeta}

    # 1. Mapping matrix: mean cosine of browser(taskType) vs reference(prompt).
    b_tasks = sorted(p.name[len("queries__"):-4] for p in (d / "browser").glob("queries__*.f32"))
    r_prompts = sorted(p.stem.split("__")[1] for p in (d / "ref").glob("queries__*.npy"))
    matrix = {}
    for t in b_tasks:
        B = load_browser(d, f"queries__{t}")
        row = {p: float(np.mean(np.sum(B * load_ref(d, f"queries__{p}"), axis=1))) for p in r_prompts}
        best = max(row, key=row.get)
        cos = np.sum(B * load_ref(d, f"queries__{best}"), axis=1)
        matrix[t] = {"best_prompt": best, "best_cos": pct(cos), "second": sorted(row.values())[-2], "all": row}
    res["query_mapping"] = matrix

    doc_map = {}
    for t in sorted(p.name[len("docs__"):-4] for p in (d / "browser").glob("docs__*.f32")):
        B = load_browser(d, f"docs__{t}")
        doc_map[t] = {p: pct(np.sum(B * load_ref(d, f"docs__{p}"), axis=1)) for p in ("raw", "document")}
    res["doc_mapping"] = doc_map

    # Cosine by document length (reference tokenizer, document prompt applied).
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("google/embeddinggemma-300m")
    docs_text = [json.loads(line)["text"] for line in (d / "docs.jsonl").read_text().splitlines()]
    lens = np.array([len(tok("title: none | text: " + t)["input_ids"]) for t in docs_text])
    cos_doc = np.sum(load_browser(d, "docs__retrieval-document") * load_ref(d, "docs__document"), axis=1)
    buckets = [(0, 128), (128, 256), (256, 512), (512, 1024), (1024, 10**9)]
    res["doc_cos_by_tokens"] = {
        f"{lo}-{hi if hi < 10**9 else 'max'}": {"n": int(m.sum()), **pct(cos_doc[m])}
        for lo, hi in buckets
        if (m := (lens >= lo) & (lens < hi)).sum()
    }

    # 2. Retrieval in each configuration.
    ref_q_key = "query" if "query" in r_prompts else "raw"
    Rq, Rd = load_ref(d, f"queries__{ref_q_key}"), load_ref(d, "docs__document")
    Bq, Bd = load_browser(d, "queries__retrieval-query"), load_browser(d, "docs__retrieval-document")
    configs = {
        "ref_query__ref_doc (official usage)": (Rq, Rd),
        "browser_query__browser_doc (taskTypes)": (Bq, Bd),
        "browser_query__ref_doc (hybrid: client query, server index)": (Bq, Rd),
        "ref_query__browser_doc": (Rq, Bd),
        "ref_raw__ref_raw (no prompts)": (load_ref(d, "queries__raw"), load_ref(d, "docs__raw")),
        "ref_query__ref_raw (prompt mismatch)": (Rq, load_ref(d, "docs__raw")),
    }
    tops = {}
    res["retrieval"] = {}
    for label, (Q, D) in configs.items():
        nd, rc, top = ndcg_recall(Q, D, qids, dids, qrels)
        res["retrieval"][label] = {"ndcg@10": nd, "recall@10": rc}
        tops[label] = top

    # 3. Top-10 overlap with the official reference ranking.
    base = tops["ref_query__ref_doc (official usage)"]
    res["top10_overlap_vs_ref"] = {
        label: float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(base, t)]))
        for label, t in tops.items()
    }

    # 4. Score shift: query-document similarity for each query's reference
    # top 100, hybrid (browser query, reference docs) vs reference only.
    S_ref, S_hyb, S_bb = Rq @ Rd.T, Bq @ Rd.T, Bq @ Bd.T
    idx = np.argsort(-S_ref, axis=1)[:, :100]
    rows = np.arange(len(qids))[:, None]
    shift = {}
    for label, S in (("hybrid", S_hyb), ("browser_only", S_bb)):
        delta = S[rows, idx] - S_ref[rows, idx]
        thr = float(np.median(S_ref[rows, idx[:, :10]]))  # a plausible cut-off
        flips = np.mean((S[rows, idx] >= thr) != (S_ref[rows, idx] >= thr))
        shift[label] = {
            "mean_abs": float(np.abs(delta).mean()),
            "p99_abs": float(np.percentile(np.abs(delta), 99)),
            "mean_signed": float(delta.mean()),
            "threshold": thr,
            "threshold_flip_rate": float(flips),
        }
    res["score_shift_top100"] = shift

    Path(f"results/{name}.json").write_text(json.dumps(res, indent=1))

    print(f"\n=== {name}: {len(qids)} queries, {len(dids)} docs")
    print("browser:", bmeta.get("chromeVersion"), "| maxInputTokens:", bmeta.get("maxInputTokens"), "| determinism:", bmeta.get("determinism"))
    print("query taskType -> best reference prompt (mean cos; runner-up mean)")
    for t, m in matrix.items():
        print(f"  {t:22s} -> {m['best_prompt']:22s} mean {m['best_cos']['mean']:.4f} min {m['best_cos']['min']:.4f} | next {m['second']:.4f}")
    print("docs (mean / min cos):")
    for t, m in doc_map.items():
        print(f"  {t:22s} raw {m['raw']['mean']:.4f}/{m['raw']['min']:.4f}  document {m['document']['mean']:.4f}/{m['document']['min']:.4f}")
    print("doc cosine by token length (retrieval-document vs document prompt):")
    for b, m in res["doc_cos_by_tokens"].items():
        print(f"  {b:10s} n={m['n']:5d} mean {m['mean']:.4f} p1 {m['p1']:.4f} min {m['min']:.4f}")
    print("score shift on reference top 100:", json.dumps(shift))
    print("retrieval (nDCG@10, R@10, top10 overlap vs official ref):")
    for label, r in res["retrieval"].items():
        print(f"  {label:62s} {r['ndcg@10']:.4f} {r['recall@10']:.4f} {res['top10_overlap_vs_ref'][label]:.3f}")
