# Local inference foundation — Day 1 (December 3, 2026 CST)

## Configuration
Native Windows, Python 3.12, Intel Core Ultra 7 155U, integrated Intel graphics,
16 GB system RAM. llama.cpp build b12957 (c1d374661), Qwen3.5-2B Q4_K_M GGUF.
Single slot, context 5888, 6 CPU threads, 10 batch threads, batch 512,
microbatch 128. Preferred backend Vulkan; CPU is the manual fallback.
Local HTTP on 127.0.0.1:8080. Context shifting and extra host prompt caching disabled.

Start with `python -m scripts.launch_server --backend vulkan` or `--backend cpu`.
Stop any existing server first. In a second terminal, run
`python -m unittest discover -s tests -v` and `python -m scripts.smoke_test`.

## Context correctness
The client formats messages with the runtime chat template, tokenizes the formatted
prompt with the actual model tokenizer, checks the budget, and sends those exact IDs.
The policy is prompt tokens + reserved generation tokens + 1 <= 5888.
The initial CPU boundary test generated all 32 output tokens at physical capacity
but reported truncation. One token of operational headroom was added and validated.
The underlying cause of the flag has not been established from source code.

| Input | Reserved output | CPU after correction | Vulkan |
|---:|---:|---|---|
| 5855 | 32 | Full generation; no truncation | Full generation; no truncation |
| 5856 | 32 | Rejected before completion | Rejected before completion |
| 5857 | 32 | Rejected before completion | Rejected before completion |

28 unit tests passed, including mocked failure paths. Live smoke and boundary
checks also passed. This is evidence for the tested configuration, not a guarantee
for arbitrary runtime versions or concurrency settings.

## CPU allocation characterization
The GGUF reports 1.88B parameters, 24 layers, 6 conventional attention layers,
2 KV heads, head dimension 256, and mixed precision averaging 5.40 bits/weight.
FP16 KV: 6 * 2 * 2 * 256 * 5888 * 2 bytes = 69 MiB.
FP32 recurrent matrix: 18 * 16 * 128 * 128 * 4 bytes = 18 MiB.
Convolution history: 18 * 3 * 6144 * 4 bytes = 1.265625 MiB (architecture-based estimate).
Both sequence-state estimates match the logged capacities at reported precision.

| Reported CPU buffer | MiB |
|---|---:|
| Mapped model buffers (55 entries) | 720.60 |
| Repacked model buffers | 490.50 |
| Attention KV | 69.00 |
| Recurrent state including convolution | 19.27 |
| Compute | 15.44 |
| Output | 0.95 |
| Sum | 1315.76 |

Same-process snapshot after warmup: working set 1929.33 MiB, private memory 958.03 MiB.
After one smoke request: working set 1961.43 MiB, private memory 980.55 MiB.
These are snapshots, not peak memory; buffer sums are not process resident memory.

## Backend comparison
Synthetic prompts, same token IDs, 32 generated tokens, EOS ignored for benchmark
only, prompt caching disabled, one warmup excluded, three measured runs per shape.
CPU reported 0/25 offloaded layers, Vulkan 25/25. Median results:

| Input tokens | CPU prefill tok/s | Vulkan prefill tok/s | CPU decode tok/s | Vulkan decode tok/s | CPU ms | Vulkan ms | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 68.85 | 234.71 | 14.77 | 15.97 | 3972.8 | 2499.9 | 1.59x |
| 512 | 76.65 | 267.26 | 15.31 | 15.88 | 8721.7 | 3972.9 | 2.20x |
| 1536 | 75.16 | 263.22 | 14.70 | 15.62 | 22525.4 | 7829.3 | 2.88x |

Vulkan is preferred on this machine due to improved median prefill and request
latency. Decode gains are smaller. Shared memory bandwidth is a plausible
constraint, not a measured bottleneck. CPU ran first; thermal/order effects,
synthetic workloads, three repetitions and CPU variability limit generalization.
Full layer offloading does not establish that every operation uses the GPU.
TTFT, peak GPU memory, and power have not been measured.

The separate usable-boundary runs took 93.858 s (CPU) and 32.630 s (Vulkan).
These are individual observations, not additional controlled benchmark medians.

## Offline and accuracy observations
With Wi-Fi reported disconnected, Vulkan smoke inference, 28 unit tests, and all
three boundary checks succeeded. This verifies the tested local inference path;
full RAG offline operation will be checked after integration. Both CPU and Vulkan
smoke answers wrongly described VRAM as non-volatile. The smoke case checks
execution, not factual accuracy, and will not be counted as held-out evaluation.

## Evidence
- `benchmarks/raw/cpu_startup.txt`
- `benchmarks/raw/context_boundary_20261204T000106_937181Z.json` (initial failure)
- `benchmarks/raw/context_boundary_20261204T000640_175472Z.json` (CPU correction)
- `benchmarks/raw/backend_benchmark_20261204T001506_487865Z.json`
- `benchmarks/raw/vulkan_offline_smoke_test.json`
- `benchmarks/raw/context_boundary_20261204T002341_014259Z.json` (Vulkan)

## Remaining work
Document ingestion, chunking, retrieval, prompt assembly, UI, evaluation, complete
application offline check, streaming/TTFT, and local HTTP security hardening.
The local server currently has no API key and reports permissive CORS; do not
expose its port to other interfaces. Verification is cached per client instance;
restart the client after changing the runtime. No automatic GPU fallback yet.
