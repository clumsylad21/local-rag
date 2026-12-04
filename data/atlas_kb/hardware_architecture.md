# Atlas hardware architecture and execution providers

Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation.

## Execution resources

Atlas Runtime abstracts three execution providers: cpu, gpu and npu. The CPU provider is available on all supported systems and is the reference path for operation compatibility. The graphics provider uses the integrated graphics device on Air and the discrete graphics device on Pro and Studio. The NPU provider is available only on the two notebook platforms and requires an NPU-compatible graph package. The presence of an execution provider in a configuration menu does not guarantee that the corresponding hardware is present or initialized.

The NPU is designed for supported low-precision graph operations. A general-purpose model file intended for CPU or graphics execution cannot simply be passed to the NPU provider. Graph compilation and operator support determine whether a package is suitable. Unsupported operations cause validation failure unless the package explicitly permits the documented partitioning path. In the default local assistant configuration, selecting npu for a general GGUF language model is not supported. The NPU path is intended for precompiled INT8 embedding graphs and selected classification tasks.

## Memory domains

The integrated graphics processor in AA14 accesses system memory shared with the CPU. An operating system reservation or a runtime allocation may reduce the capacity available for other processes. Shared graphics memory is not an additional physical memory bank. AP16 and AS01 have dedicated memory attached to their discrete graphics devices. The standard capacities are 8 GB and 16 GB respectively. Transfers between host memory and discrete graphics memory can contribute to startup and inference overhead.

Model weights, sequence state, temporary activations and execution workspace all consume memory. Increasing a generation context limit can increase the sequence-state allocation even when the model weights stay unchanged. Quantized model files reduce storage and some runtime memory costs, but file size alone is not a complete estimate of resident memory. NPU graph packages have separate compilation and workspace requirements. A larger CPU memory configuration cannot eliminate a discrete GPU capacity limit without a supported offloading strategy.

## Performance terminology

Prefill processes input tokens before generation; decode produces subsequent output tokens. The former is often sensitive to prompt length, while the latter repeatedly accesses model and sequence state. A throughput measurement taken from a synthetic workload is not a guarantee for an interactive assistant. Report the execution provider, model identifier, input length, generated token count and power condition when comparing results.

The NPU's advertised TOPS rating describes peak low-precision operation throughput. It does not express token-generation speed or supported context length. Runtime logs distinguish device discovery, provider initialization and successful graph execution. An initialized provider may still reject a particular graph if its operator set is unsupported.

## Diagnostic counters

Device memory used is reported in MiB in the runtime diagnostics panel. Processor package temperature is reported in degrees Celsius. The active provider field names the execution path used for the last completed request. The selected provider field reflects user configuration and can differ from active provider when CPU fallback is enabled. For reliable diagnosis, capture both fields alongside the request identifier.
