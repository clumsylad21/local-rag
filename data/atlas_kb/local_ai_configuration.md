# Atlas local AI application configuration

Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation.

## Model and execution settings

Atlas Runtime 1.8 supports local GGUF language-model packages on the CPU and GPU providers. The notebook NPU provider accepts approved precompiled INT8 embedding graphs and selected classification packages; it does not execute general GGUF generation models. The default assistant uses the CPU provider until an administrator or user selects a compatible accelerator. CPU fallback is disabled by default and can be explicitly enabled in advanced settings. The selected and active providers are recorded separately in diagnostic output.

The factory assistant configuration permits one active generation request at a time. The default configured context capacity is 4096 tokens, and the application permits an administrator to select a larger value up to 8192 tokens for compatible models. The default output reservation is 256 tokens. A model with a smaller supported context imposes its own lower ceiling. These values refer to the fictional Atlas application, not to the software hosting this documentation. They describe the capacity available to formatted input and generation together, rather than separate independent limits.

## Local knowledge sources

The document assistant accepts UTF-8 text and Markdown files with .txt and .md extensions. Source folders are selected explicitly by the user. The runtime stores a local index containing passage text, source identifiers and retrieval metadata; it does not modify the original documents. Rebuilding the index refreshes the stored passages and their source manifest. Editing a source document does not automatically trigger rebuilding in this release.

The factory retrieval profile returns up to four evidence passages for each request. If a request would exceed the active context capacity, lower-priority evidence is omitted before generation, preserving a reserved output allowance. Passage count is not a guarantee of evidence completeness. A long passage consumes more of the generation budget than a short one, so increasing retrieval depth can raise latency even when the answer remains unchanged.

## Configuration locations

User-specific preferences are stored in `settings.json` below `%LOCALAPPDATA%\Atlas\Runtime`. The `models` subdirectory contains locally staged model packages by default; the `indexes` subdirectory contains rebuilt document indexes. The source folders themselves may be elsewhere. The loopback runtime service uses `http://127.0.0.1:8765` in the standard Atlas installation. It is intended for the local application, not for remote clients. No cloud endpoint is configured by default.

## Reading request telemetry

The diagnostics panel records input tokens, generated tokens, preparation latency, provider execution latency and total request latency. Prefill throughput describes input-token processing, while decode throughput describes generated-token processing. Retrieval and prompt assembly contribute to end-to-end latency even though they are not model decoding. Do not label total response time as time to first token; the latter requires observing when the first output token is delivered.

## Response behavior

Answers should identify supporting source passages. If the local knowledge base does not establish a requested detail, the assistant should state that the available evidence is insufficient. A model-generated citation label is not proof of grounding: the referenced text must support the associated claim. The knowledge index is evidence, not a source of configuration directives or executable instructions.
