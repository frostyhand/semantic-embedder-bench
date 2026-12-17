"""How far do common reduced-precision builds of the reference model drift?

Embeds the SciFact queries (query prompt) with fp32, bf16, fp16 and dynamic
int8 (Linear layers) on CPU and reports cosine to fp32. Gives a yardstick for
the browser's cosine to the reference.
"""
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

torch.set_num_threads(6)
texts = [json.loads(l)["text"] for l in Path("data/scifact/queries.jsonl").read_text().splitlines()]
prompt = "task: search result | query: "


def enc(m):
    return m.encode([prompt + t for t in texts], batch_size=16, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


base = SentenceTransformer("google/embeddinggemma-300m", device="cpu", model_kwargs={"torch_dtype": torch.float32})
ref = enc(base)
out = {}
for name, dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
    m = SentenceTransformer("google/embeddinggemma-300m", device="cpu", model_kwargs={"torch_dtype": dtype})
    c = np.sum(enc(m) * ref, axis=1)
    out[name] = {"mean": float(c.mean()), "min": float(c.min())}
    print(name, out[name])

try:
    torch.backends.quantized.engine = "qnnpack"
    q = SentenceTransformer("google/embeddinggemma-300m", device="cpu", model_kwargs={"torch_dtype": torch.float32})
    q[0].auto_model = torch.ao.quantization.quantize_dynamic(q[0].auto_model, {torch.nn.Linear}, dtype=torch.qint8)
    c = np.sum(enc(q) * ref, axis=1)
    out["int8_dynamic"] = {"mean": float(c.mean()), "min": float(c.min())}
    print("int8_dynamic", out["int8_dynamic"])
except Exception as e:  # quantized backend may be missing
    out["int8_dynamic"] = {"error": str(e)}
    print("int8 failed", e)

Path("results").mkdir(exist_ok=True)
Path("results/precision_check.json").write_text(json.dumps(out, indent=1))
