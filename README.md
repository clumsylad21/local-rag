# Local RAG

A fully local retrieval-augmented generation application
designed around explicit context management, grounded
responses, reproducible evaluation, and performance
observability.

## Project Objectives

- Fully offline LLM inference and document retrieval.
- Strict context window below 6,000 tokens.
- Markdown and plain-text document ingestion.
- Grounded answers with source citations.
- Accuracy and latency evaluation.
- Modular, testable software architecture.

## Current Implementation

The initial local inference foundation is implemented.

- Native llama.cpp inference server.
- Qwen3.5-2B Q4_K_M GGUF model.
- Exact model-specific chat template formatting.
- Direct token-based inference.
- Explicit context-budget validation.
- Runtime response validation.
- Structured inference latency telemetry.
- 11 passing context-budget unit tests.

## Development Environment

- Windows 11 x64
- Intel Core Ultra 7 155U
- 16 GB RAM
- Intel integrated graphics with Vulkan support
- Python 3.12.10
- llama.cpp build b12957

## Context Management

The runtime is configured with a single inference slot
and a context capacity of 5,888 tokens.

The application validates formatted prompt tokens and
reserved generation tokens before submitting an
inference request.

## Testing

Run context-budget unit tests:

    python -m unittest discover -s tests -v

With the local llama.cpp server running, execute:

    python -m scripts.smoke_test

## Project Status

This repository is under active development.

The local inference foundation is functional.
Document ingestion, retrieval, streaming, the chat
interface, and comprehensive evaluation are upcoming.
