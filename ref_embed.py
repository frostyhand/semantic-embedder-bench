"""Embed the same strings with the open-weight reference model.

For queries, every prompt the model card defines is tried (plus no prompt), so
the analysis can tell which prompt, if any, each browser taskType applies.
Writes data/<ds>/ref/<kind>__<prompt>.npy (float32, L2-normalized).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL = "google/embeddinggemma-300m"
DATASETS = sys.argv[1:] or ["scifact", "nfcorpus"]
device = os.environ.get("DEVICE", "cpu")
model = SentenceTransformer(MODEL, device=device, model_kwargs={"torch_dtype": torch.float32})
prompts = dict(model.prompts)
print("device", device, "max_seq_length", model.max_seq_length)
print("prompts", json.dumps(prompts, indent=1))

query_prompts = {"raw": ""} | prompts
doc_prompts = {"raw": "", "document": prompts.get("document", "title: none | text: ")}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


for name in DATASETS:
    d = Path("data") / name
    out = d / "ref"
    out.mkdir(exist_ok=True)
    meta = {"model": MODEL, "device": device, "max_seq_length": model.max_seq_length, "prompts": prompts}
    for kind, plist in (("queries", query_prompts), ("docs", doc_prompts)):
        items = read(d / f"{kind}.jsonl")
        texts = [x["text"] for x in items]
        for key, prefix in plist.items():
            f = out / f"{kind}__{key}.npy"
            if f.exists():
                continue
            emb = model.encode(
                [prefix + t for t in texts],
                batch_size=int(os.environ.get("BATCH", "8")),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)
            np.save(f, emb)
            print(name, kind, key, emb.shape)
    # Token counts, to see where truncation could differ.
    tok = model.tokenizer
    lens = [len(tok(x["text"])["input_ids"]) for x in read(d / "docs.jsonl")]
    meta["doc_tokens"] = {"p50": float(np.median(lens)), "p99": float(np.percentile(lens, 99)), "max": int(max(lens))}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
