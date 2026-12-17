"""Write BEIR test sets as queries.jsonl, docs.jsonl, qrels.json.

Both the browser and the reference model embed exactly these strings.
Documents are "<title>. <text>" (or the text alone) because the browser API
takes one plain string per input.
"""
import json
import sys
from pathlib import Path

from datasets import load_dataset

DATASETS = sys.argv[1:] or ["scifact", "nfcorpus"]

for name in DATASETS:
    out = Path("data") / name
    out.mkdir(parents=True, exist_ok=True)
    corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    queries = load_dataset(f"BeIR/{name}", "queries", split="queries")
    qrels = load_dataset(f"BeIR/{name}-qrels", split="test")

    rel: dict[str, dict[str, int]] = {}
    for r in qrels:
        if int(r["score"]) > 0:
            rel.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])

    with open(out / "docs.jsonl", "w") as f:
        for d in corpus:
            title = (d["title"] or "").strip()
            text = (d["text"] or "").strip()
            s = f"{title}. {text}" if title else text
            f.write(json.dumps({"id": str(d["_id"]), "text": s}) + "\n")

    n_q = 0
    with open(out / "queries.jsonl", "w") as f:
        for q in queries:
            if str(q["_id"]) in rel:
                f.write(json.dumps({"id": str(q["_id"]), "text": q["text"].strip()}) + "\n")
                n_q += 1

    (out / "qrels.json").write_text(json.dumps(rel))
    print(name, "docs", len(corpus), "queries", n_q)
