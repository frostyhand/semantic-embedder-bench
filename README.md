# Chrome SemanticEmbedder vs its reference model

How close are the vectors Chrome's built-in `SemanticEmbedder` returns for
`embeddingSpace: "embeddinggemma-300m"` to the open-weight reference model
`google/embeddinggemma-300m`? This matters for the hybrid case the explainer
describes: query embedded in the browser, catalog indexed on a server with
the open weights.

Run on 17 Dec 2026.

## Setup

- Browser: Chrome 159.0.8154.59 (macOS, Apple M4), separate throwaway profile,
  `--enable-features=AIEmbeddingsAPI,AIEmbeddingsAPIForWorkers`, headless.
  The model is the `AI Embeddings` component Chrome downloads on first `create()`.
- Reference: `google/embeddinggemma-300m` at revision `57c266a740f537b4dc058e1b0cda161fd15afa75`,
  sentence-transformers 5.x, PyTorch fp32 (Apple MPS), L2-normalized, max 2048 tokens.
- Data: BEIR SciFact (300 test queries, 5,183 docs) and NFCorpus (323, 3,633).
  Both sides embed exactly the same strings; documents are `"<title>. <text>"`.
- Queries embedded in the browser with every `taskType` and with none; documents
  with `retrieval-document`. Reference embeds every prompt in the model card.

## Results

### 1. taskType maps to the model card prompts

| browser `taskType` | reference prompt it matches |
|---|---|
| (none) | no prompt |
| `retrieval-query` | `task: search result \| query: ` |
| `retrieval-document` | `title: none \| text: ` |
| `semantic-similarity` | `task: sentence similarity \| query: ` |
| `classification` | `task: classification \| query: ` |
| `clustering` | `task: clustering \| query: ` |

### 2. Vector agreement, browser vs reference (cosine)

| | SciFact mean | SciFact min | NFCorpus mean | NFCorpus min |
|---|---|---|---|---|
| queries, `retrieval-query` | 0.961 | 0.933 | 0.964 | 0.895 |
| queries, no taskType | 0.943 | 0.890 | 0.924 | 0.815 |
| queries, all six taskTypes | 0.943 to 0.966 | 0.865 | 0.924 to 0.966 | 0.815 |
| docs, `retrieval-document` | 0.961 | 0.887 | 0.962 | 0.900 |

Yardstick: the same reference model cast to bf16 stays at cosine ≥ 0.998 to fp32
(min over SciFact queries). fp16 overflows to NaN.

By document length (tokens, document prompt included):

| tokens | SciFact mean | NFCorpus mean |
|---|---|---|
| < 128 | 0.965 | 0.965 |
| 128 to 256 | 0.963 | 0.965 |
| 256 to 512 | 0.960 | 0.962 |
| 512 to 1024 | 0.956 | 0.957 |
| > 1024 | 0.920 | 0.927 |

The browser reads up to 2048 tokens including special tokens and the prompt
(measured by prefix search, `window.mjs`), the same as the reference, so the
drop is not truncation. `semanticEmbedder.maxInputTokens` is `undefined` on 159.

Within one browser, output is deterministic: identical on repeat and
independent of batch composition (cosine 1.0, 20 samples).

### 3. Retrieval

nDCG@10 / top-10 overlap with the reference-only ranking:

| configuration | SciFact | NFCorpus |
|---|---|---|
| reference query, reference docs | 0.790 / 100% | 0.392 / 100% |
| browser query, browser docs | 0.775 / 82% | 0.385 / 81% |
| **browser query, reference docs (hybrid)** | **0.783 / 87%** | **0.385 / 86%** |
| reference query, browser docs | 0.776 / 87% | 0.384 / 86% |
| no prompts on either side (a browser ignoring taskType) | 0.775 / 70% | 0.349 / 61% |

Score shift on each query's reference top 100 (hybrid vs reference): mean
|Δcos| 0.013, p99 0.046 to 0.048, mean signed −0.007 to −0.008. At a cut-off set
at the median top-10 reference score, 1.7% (SciFact) and 2.7% (NFCorpus) of
pairs flip; browser-only 2.8% and 3.9%.

### 4. Shortened vectors (Matryoshka prefixes)

EmbeddingGemma is trained so the first 512, 256 or 128 values, renormalized,
work as smaller embeddings. Browser vectors keep that property: agreement with
the reference stays at about 0.96 at every length, and the quality loss from
shortening tracks the reference model's own loss (`mrl.py`, `results/mrl.json`).

nDCG@10, reference only / browser only / hybrid:

| values kept | SciFact | NFCorpus |
|---|---|---|
| 768 | 0.790 / 0.775 / 0.783 | 0.391 / 0.385 / 0.385 |
| 512 | 0.785 / 0.769 / 0.784 | 0.391 / 0.386 / 0.385 |
| 256 | 0.780 / 0.760 / 0.770 | 0.372 / 0.361 / 0.360 |
| 128 | 0.761 / 0.751 / 0.747 | 0.331 / 0.327 / 0.322 |

### 5. Same Chrome, different settings and architectures

Same inputs (300 SciFact queries, the first 512 documents) re-embedded with
the same Chrome 159 on the same M4, compared with the main run (`backend.py`,
`results/backend.json`):

| setting | cosine to main run, mean / min | bit-identical vectors |
|---|---|---|
| defaults again | 1.000000 / 1.000000 | 812 of 812 |
| `PassageEmbedder:AllowGpuExecution/true` | 1.000000 / 1.000000 | 812 of 812 |
| one thread per priority | 1.000000 / 1.000000 | 812 of 812 |
| Chrome's x86_64 build under Rosetta 2 (128 docs) | 0.9988 / 0.9976 | 3 of 428 |

The embeddings service runs TFLite with the XNNPACK CPU delegate; allowing
GPU execution did not change that in 159 (the log still says CPU, and the
vectors are identical). Thread count changes speed, not results. The x86_64
build (confirmed: the `PassageEmbeddingsService` process runs under Rosetta)
uses different CPU kernels and lands about 0.999 from the arm64 vectors, the
same distance to the reference (0.961), and 97.5% top-10 overlap on the full
SciFact index (98% same first result, 32% identical top-10 order). So the
0.96 gap to the reference comes from the shipped model, while devices spread
by about 0.998. Rosetta is not a real Intel CPU; a native x86 or Windows run
would firm this up.

## Files

- `prep_data.py` writes `data/<ds>/{queries,docs}.jsonl, qrels.json`
- `bench_browser.mjs` embeds them in Chrome (checkpointed), `probe.mjs` checks the API
- `ref_embed.py` embeds them with the reference model
- `analyze.py` writes `results/<ds>.json`
- `window.mjs` finds the browser input window, `precision_check.py` the bf16/fp16 yardstick
- `mrl.py` scores shortened vectors
- `backend.py` compares settings and architectures; `chrome-x86.sh` launches the x86_64 build under Rosetta 2

## Reproduce

```
npm install
uv venv .venv && uv pip install -p .venv sentence-transformers torch datasets numpy
.venv/bin/python prep_data.py scifact nfcorpus
node probe.mjs --create          # downloads the model into ./.chrome-profile
node bench_browser.mjs data/scifact && node bench_browser.mjs data/nfcorpus
DEVICE=mps .venv/bin/python ref_embed.py scifact nfcorpus
.venv/bin/python analyze.py scifact nfcorpus
```

The reference model is gated on Hugging Face; accept its terms and log in first.
Run the browser and the reference steps one after the other on Apple silicon:
both use the GPU and the reference run can stall when they overlap.

Code: MIT. Results in `results/` are CC BY 4.0. BEIR data is not redistributed here.
