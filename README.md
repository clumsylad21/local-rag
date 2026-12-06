# Local RAG — an offline technical knowledge assistant

A resource-conscious retrieval-augmented generation application for a Windows AI PC.
It answers questions about a fictional Atlas product knowledge base, displays source
passages, and reports retrieval, context and inference measurements. All inference
and retrieval run locally after one-time artifact setup; the corpus is synthetic,
not HP product documentation.

## Quick start (Windows PowerShell)

Tested on Windows 11, Intel Core Ultra 7 155U, 16 GB installed RAM, Intel integrated
graphics, Python 3.12.10 and llama.cpp build `b12957-c1d374661`.

Clone the repository and run from its root. Create the environment if not already set up:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy==2.2.6 onnxruntime==1.22.1 tokenizers==0.21.2
```

One-time setup requires internet access and the following local artifacts (not
committed to Git because of their size):

- Windows x64 Vulkan-capable llama.cpp build `b12957-c1d374661` from the
  [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases), including its
  companion DLLs in `runtime/`; executable `runtime/llama-server.exe`.
  Recorded archive: `llama-b12957-bin-win-vulkan-x64.zip`, SHA-256:
  `40ab77c71e1e4cbe17d4ee3b307b3e6853121aa8de560d448dff7bd5162ab00d`
  (original setup record; archive not rehashed during final verification).
- Qwen3.5-2B Q4_K_M GGUF at `models/Qwen3.5-2B-Q4_K_M.gguf`, from
  [unsloth/Qwen3.5-2B-GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/718c63702535e6f3cc1318de25f020b258d6cdf5),
  recorded revision `718c63702535e6f3cc1318de25f020b258d6cdf5`.
  SHA-256: `cbb39d5102a6e6ef9675912b1c21d02335f4374c6bc267faa6cb96d7987d4a7b`.
  The local model hash was recomputed on December 6, 2026 and matched the original setup record.
- The pinned MiniLM ONNX model and tokenizer, installed by the existing setup helper:

```powershell
python -m scripts.setup_embeddings
python -m scripts.setup_embeddings --check
```

The embedding helper downloads and verifies the pinned artifact; the runtime
itself does not download models. The CPU backend is a manual alternative when
Vulkan is unavailable.

Start two terminals in the repository root, both with the virtual environment active.

**Terminal 1 — inference runtime**

```powershell
python -m scripts.launch_server --backend vulkan
```

For CPU use `--backend cpu` instead. Wait until the server is ready.

**Terminal 2 — local application**

```powershell
python -m scripts.local_chat
```

Type `http://127.0.0.1:8765/` directly into your browser. Both servers listen
on loopback. Use Ctrl+C in each terminal to stop them. A direct terminal-only
alternative is `python -m scripts.application_smoke`.

### Example questions

- What is the maximum supported RAM capacity of the Atlas Air 14?
- Does it support memory upgrades after purchase?
- What is the exact manufacturer part number of the soldered LPDDR memory chip in the Atlas Air 14?
- Who won the 2018 FIFA World Cup?

The last two illustrate missing in-domain evidence and out-of-domain rejection,
respectively. The browser exposes retrieved passages and diagnostic measurements;
citations are not guaranteed to be correct.

## Architecture

```text
Browser (local HTML/CSS/JS)
  -> HTTPServer /ask, /reset (127.0.0.1:8765)
  -> ChatSession -> LocalRAGApplication.ask()
  -> history selection / bounded retrieval query
  -> BM25 + CPU MiniLM ONNX dense search -> RRF -> cosine relevance gate
  -> exact-token evidence packing -> LlamaClient
  -> llama.cpp /completion (127.0.0.1:8080)
  -> answer + source provenance + telemetry + citation diagnostics
```

Index only `data/atlas_kb/`: 15 documents, 117 chunks. The indexes are built once
per process. Dense vectors are normalized 384-dimensional FP32 embeddings;
exact dot product search suffices at this corpus size. The application uses
candidate depth 10, RRF constant 60, top five passages, a 256-token MiniLM query
limit, a 1,200-token history budget, a 1,600-token evidence budget, and a
256-token reserved generation limit. The raw dense cosine gate uses the
development-calibrated threshold `0.3310963916778564`.

The native runtime formats and tokenizes messages using the actual model tokenizer.
The client enforces `prompt + reserved output + 1 <= 5888` before completion
and checks the runtime's reported token counts and truncation status. One runtime
slot, no context shifting, no prompt reuse in measured application calls.

## Results

Frozen application: `94307f32086581cc530b2c138c0419f27593c8f4`.
Final held-out run: 36 scored turns (32 answerable, 4 unanswerable).

| Metric | Result |
|---|---:|
| Annotated group Recall@5 / packed recall | 96.35% / 96.35% |
| Complete evidence coverage | 30/32 |
| Fully correct responses (AI-assisted review) | 30/36 (83.33%) |
| Correct abstentions (AI-assisted review) | 4/4 |
| Grounded material claims (AI-assisted review) | 64/71 (90.14%) |
| Correctly cited material claims (AI-assisted review) | 30/71 (42.25%) |
| Median / P95 application latency | 6.07 / 80.32 s |
| Median retrieval latency | 15.92 ms |
| Median actual context occupancy | 16.06% |
| Regression tests | 133 passed, 1 skipped, 0 failed |

P95 is retained including anomalous slowdowns. A separate 12-repeat fixed
development workload produced 6.28–9.14 s latency without reproducing the extreme
spikes. This is a small synthetic procedural holdout and one hardware platform,
not an independently blind or production-scale benchmark.

## Reproduce and inspect

```powershell
python -m unittest discover -s tests -v
Get-NetTCPConnection -State Listen -LocalPort 8080,8765 |
    Select-Object LocalAddress, LocalPort, State
```

For benchmarking stop the browser server, keep the selected llama.cpp runtime
running, and choose fresh output paths (do not overwrite the archived results).

```powershell
python -m scripts.evaluate_final --split dev --backend-label Vulkan --output benchmarks/raw/recheck_dev.json
python -m scripts.evaluate_final --split heldout --backend-label Vulkan --output benchmarks/raw/recheck_heldout.json
$llamaPid = (Get-NetTCPConnection -State Listen -LocalAddress 127.0.0.1 -LocalPort 8080).OwningProcess
python -m scripts.characterize_runtime --llama-pid $llamaPid --backend-label Vulkan --output benchmarks/raw/recheck_runtime.json
python -m scripts.review_g3 --report benchmarks/raw/final_heldout.json --review benchmarks/raw/final_heldout_review.json
```

The two final runners were added after application freeze. See their `--help`
and checkpoint checks before reproducing on a later commit. A fresh result has
a different hash and requires a separate semantic review; never reuse the old
ratings with a changed raw report. Backend labels are operator supplied.

## Documentation

- [Architecture and decisions](docs/final_architecture.md)
- [Accuracy and failure analysis](docs/final_accuracy.md)
- [Performance and memory characterization](docs/final_performance.md)
- [Inference foundation and boundary tests](docs/inference_foundation.md)
- [Dataset protocol](evaluation/README.md)
- [Relevance gate](docs/relevance_gate.md)
- [Reranker experiment](docs/reranker_experiment.md)

## Scope and limitations

Single-user, non-streaming, local application. No vector database, cloud inference,
PDF parsing, NPU execution, automatic backend fallback or multi-user deployment.
Documents are rebuilt into indexes at startup. Relevance is a heuristic, not an
answerability guarantee. Retrieved passages are evidence, not trusted instructions;
prompt controls and local HTTP checks are not a comprehensive security audit.
Do not expose either server to the network. The small model can misread numerical
and version constraints or omit citations. The current review is AI-assisted and
should be verified by the project author before submission.
