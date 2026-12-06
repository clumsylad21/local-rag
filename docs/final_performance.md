# Final performance and memory characterization

## Environment and methodology

Windows 11, Intel Core Ultra 7 155U, 16 GB installed RAM, integrated Intel graphics,
Python 3.12.10, llama.cpp b12957-c1d374661, Qwen3.5-2B Q4_K_M, context 5888, one slot.
Final runs were operator-labeled Vulkan. This is not an automatic device-placement
verification; the earlier backend benchmark separately verified 25/25 reported
offloaded layers for Vulkan.

The 36-question held-out run uses one request per question without warmup or retry.
The fixed development workload repeats D001 with empty history, two warmup requests
excluded and 12 measured requests. The runtime is already loaded at baseline.
Memory sampled with Windows native APIs approximately every 250 ms; measurements
include sampler overhead and exclude browser transport.

## Earlier CPU versus Vulkan experiment

Same synthetic input token IDs, 32 generated tokens, EOS ignored for that
benchmark only, no prompt reuse, three repetitions per shape and one warmup.
CPU ran first; hardware/order effects were not isolated.

| Prompt tokens | CPU prefill tok/s | Vulkan prefill tok/s | CPU decode tok/s | Vulkan decode tok/s | Median request speedup |
|---:|---:|---:|---:|---:|---:|
| 128 | 68.85 | 234.71 | 14.77 | 15.97 | 1.59x |
| 512 | 76.65 | 267.26 | 15.31 | 15.88 | 2.20x |
| 1536 | 75.16 | 263.22 | 14.70 | 15.62 | 2.88x |

Vulkan's larger prefill improvement motivates backend selection. Decode's smaller
improvement is consistent with a memory-bandwidth-sensitive workload, not proof
of a measured memory-bandwidth bottleneck.

## Final run summaries

| Metric | Held-out (36) | Fixed workload (12) |
|---|---:|---:|
| Mean application latency | 13.290 s | 7.505 s |
| Median latency | 6.075 s | 7.117 s |
| P95 (nearest rank) | 80.319 s | 9.142 s |
| Maximum latency | 90.418 s | 9.142 s |
| Median retrieval | 15.916 ms | 13.521 ms |
| Median context preparation | 190.996 ms | 217.894 ms |
| Median inference request | 5820.102 ms | 6874.035 ms |
| Median prefill tok/s | 325.478 | 177.567 |
| Median decode tok/s | 17.258 | 13.092 |
| Median input tokens | 889.5 | 787 |
| Median output tokens | 51 | 35 |
| Index startup | 3.814 s | 3.795 s |

Inference requests account for 98.20% and 96.64% of mean total latency, respectively.
Retrieval accounts for about 0.16% and 0.33%. These are ratios of mean times,
not medians or hardware utilization. The two workloads are different; the second
run is not a controlled comparison of average quality/latency with the first.
With n=12, nearest-rank P95 equals the observed maximum.

### Held-out context and anomaly

Median actual prompt+generated occupancy 16.06%; maximum 20.41%. No output-limit
stops or truncation. No additional annotated evidence loss in packing. This
does not imply a 16% KV allocation: the runtime may preallocate sequence state
for the entire configured capacity.

H008–H011 took 26.94, 80.32, 70.31 and 90.42 seconds. Runtime prefill and/or decode
rates fell sharply. Keep these requests in the official distribution, including P95.
The fixed workload did not reproduce these extreme slowdowns.

### Fixed workload variability

All 12 requests produced identical answers and source rankings, with 787 input
and 35 output tokens and `cache_n=0`. Min/max latency 6.276/9.142 s, ratio 1.457,
sample coefficient of variation 14.21%. First six requests averaged 8.278 s;
last six 6.731 s (18.69% lower). Identical request sizes do not eliminate
hardware or OS variability.

| Request | Total s | Prefill tok/s | Decode tok/s | Median available RAM MiB | Reported AC status |
|---|---:|---:|---:|---:|---|
| run_01 | 8.967 | 133.88 | 12.05 | 472.8 | True |
| run_02 | 7.250 | 168.64 | 14.43 | 435.9 | True |
| run_03 | 6.946 | 204.12 | 11.96 | 469.1 | mixed |
| run_04 | 8.950 | 144.20 | 10.47 | 826.3 | mixed |
| run_05 | 9.142 | 147.15 | 10.67 | 386.9 | True |
| run_06 | 8.413 | 148.51 | 11.83 | 386.4 | True |
| run_07 | 6.984 | 193.14 | 12.96 | 608.8 | mixed |
| run_08 | 7.332 | 169.14 | 13.22 | 725.3 | mixed |
| run_09 | 6.533 | 197.28 | 14.73 | 768.5 | True |
| run_10 | 6.276 | 227.88 | 13.42 | 736.0 | mixed |
| run_11 | 6.875 | 185.99 | 13.83 | 753.5 | mixed |
| run_12 | 6.387 | 215.19 | 13.51 | 728.3 | mixed |


## Memory measurements

All stage values below are medians in MiB. Working set is resident process memory;
private bytes measure private commit, not necessarily resident RAM. The runtime
was loaded before this experiment, so there is no unloaded-system baseline.

| Stage | Python working set | Python private | llama.cpp working set | llama.cpp private | Available system RAM |
|---|---:|---:|---:|---:|---:|
| runtime_idle | 23.61 | 14.96 | 8.82 | 2248.37 | 611.25 |
| initializing | 245.45 | 781.18 | 8.82 | 2248.37 | 554.35 |
| engine_idle | 253.73 | 781.45 | 10.50 | 2248.37 | 558.09 |
| warmup | 253.92 | 813.51 | 66.11 | 2226.21 | 459.93 |
| measured_inference | 254.05 | 813.41 | 86.38 | 2245.52 | 646.54 |
| post_inference_idle | 254.21 | 813.41 | 108.90 | 2248.37 | 698.95 |


Dense matrix shape (117,384), float32: 179,712 bytes = 175.5 KiB. This is the
matrix only, not the encoder, documents, Python objects or BM25 index.

Python working set stabilizes near 254 MiB, private commit near 813 MiB after
warmup. llama.cpp private commit is about 2.19 GiB; working set is unusually low
(8.82 MiB at initial idle, 86.38 MiB median during requests). GPU allocations and
mapped/paged memory complicate these observations. Do not interpret low working
set as total model footprint; do not add private bytes and working sets as if they
were separate physical allocations. On integrated graphics, GPU memory uses
system resources; GPU memory itself was not measured here.

Available RAM was low: 271 MiB minimum during measured inference out of 15,819
MiB usable. Later requests generally had higher available RAM and lower latency.
There were 14 reported AC-status transitions during the sampled experiment, with
battery percentage 98% at transition samples. The cause of the status changes
is unknown. Memory headroom and power-state reporting are confounders, not
proven causes of the held-out spikes. No page fault, GPU utilization, clocks,
temperature or power measurements were collected; no claim of thermal throttling
or actual power-source switching is warranted.

Stable Python memory over this short window is encouraging, not a long-duration
leak test. Sampled peaks are lower bounds, not guaranteed instantaneous maxima.

## Evidence and scope

- `benchmarks/raw/backend_benchmark_20261204T001506_487865Z.json`
- `benchmarks/raw/final_heldout.json`
- `benchmarks/raw/final_runtime_characterization.json`
- `docs/inference_foundation.md`

No streaming/observed TTFT, NPU performance, energy efficiency, large-corpus scaling,
or multi-user throughput was measured. The final application remains frozen;
future profiling should control memory pressure and power state and collect
hardware and OS counters rather than discarding existing anomalous measurements.
