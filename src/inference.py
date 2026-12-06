
"""Local llama.cpp inference client with explicit context validation."""

import json
import time
from urllib.request import Request, urlopen


# External assignment ceiling versus the actual single-slot runtime capacity.
ASSIGNMENT_CONTEXT_LIMIT = 6000
CONTEXT_SIZE = 5888
# The pinned runtime reports truncation at full context occupancy.
CONTEXT_HEADROOM = 1


# A distinct exception lets context packing skip oversized passages without
# swallowing unrelated invalid-argument errors.
class ContextBudgetError(ValueError):
    """Raised when a request exceeds the available context."""


# Pure token-budget check: prompt + reserved generation + headroom <= context.
# Returns unused capacity; raises before inference if the request cannot fit.
def validate_budget(
    prompt_tokens: int,
    max_tokens: int,
    context_size: int = CONTEXT_SIZE,
) -> int:
    """Validate token counts and return remaining context capacity."""

    # Exact integer checks also reject bool, which is a subclass of int.
    if type(prompt_tokens) is not int or prompt_tokens <= 0:
        raise ValueError("Prompt token count must be a positive integer.")

    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("Generation limit must be a positive integer.")

    if (
        type(context_size) is not int
        or not 0 < context_size <= ASSIGNMENT_CONTEXT_LIMIT
    ):
        raise ValueError("Invalid context capacity.")

    # Reserve the worst-case output length before submitting any generation request.
    remaining = context_size - CONTEXT_HEADROOM - prompt_tokens - max_tokens

    # Zero remaining is valid: the safety margin has already been subtracted.
    if remaining < 0:
        raise ContextBudgetError(
            f"Context exceeded: {prompt_tokens} input + "
            f"{max_tokens} output + {CONTEXT_HEADROOM} headroom > "
            f"{context_size} tokens."
        )

    return remaining


# HTTP adapter shared by context packing and generation. This class has no
# knowledge of retrieval, source documents or the RAG ranking policy.
class LlamaClient:
    """Communicate with a locally running llama.cpp server."""

    # Store the endpoint and expected runtime configuration; verify lazily.
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        timeout: float = 180.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.context_size = CONTEXT_SIZE
        # Client construction does not start the server or open a connection.
        self._verified = False

    # Common synchronous transport for every server endpoint. Convert Python
    # objects to JSON bytes, send the request, then decode the JSON response.
    def _request(self, endpoint: str, payload=None):
        # Serialize request bodies for the local HTTP boundary; GET has no payload.
        data = None if payload is None else json.dumps(payload).encode("utf-8")

        # Construct the request here; actual I/O begins at urlopen below.
        request = Request(
            self.base_url + endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if payload is None else "POST",
        )

        # The context manager closes the response even if JSON parsing fails.
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    # Fail fast if the running server cannot satisfy our single-slot assumptions.
    # Readiness, reported context and actual slot capacity must all agree.
    def verify_server(self):
        """Fail if the runtime configuration is unexpected."""

        # Clear stale verification before beginning a fresh check.
        self._verified = False

        # 1. Check readiness before querying runtime configuration.
        health = self._request("/health")

        if health.get("status") != "ok":
            raise RuntimeError("Inference server is not ready.")

        # 2. Inspect configured context and number of inference slots.
        props = self._request("/props")

        actual_context = props["default_generation_settings"]["n_ctx"]

        if actual_context != self.context_size:
            raise RuntimeError(
                f"Unexpected context: {actual_context}; "
                f"expected {self.context_size}."
            )

        if props["total_slots"] != 1:
            raise RuntimeError("Expected exactly one inference slot.")

        # 3. Verify the capacity of the actual slot used for inference.
        # Check actual per-slot capacity as well as the server-wide properties.
        slots = self._request("/slots")

        if not isinstance(slots, list) or len(slots) != 1:
            raise RuntimeError("Unexpected slot configuration.")

        if slots[0]["n_ctx"] != self.context_size:
            raise RuntimeError("Slot context capacity mismatch.")

        # Mark verified only after every explicit check passes. Model/build
        # identities are returned for diagnostics, not compared to expected IDs.
        self._verified = True

        return {
            "context_size": actual_context,
            "slots": props["total_slots"],
            "model": props["model_alias"],
            "runtime": props["build_info"],
        }

    # Convert role/content dictionaries to one model-formatted prompt string.
    # /apply-template performs formatting only; it does not generate an answer.
    def format_messages(self, messages: list[dict]) -> str:
        # Let the loaded model's chat template define role markers and formatting.
        result = self._request(
            "/apply-template",
            {
                "messages": messages,
                # Request non-thinking template formatting for concise RAG answers.
                "chat_template_kwargs": {
                    "enable_thinking": False,
                },
            },
        )

        return result["prompt"]

    # Convert formatted text into a list of integer vocabulary IDs via llama.cpp.
    # Both context packing and final generation use the same tokenizer.
    def tokenize(self, text: str) -> list[int]:
        # Count actual model tokens, including recognized template control markers.
        result = self._request(
            "/tokenize",
            {
                "content": text,
                # Allow model-configured special tokens and parse role/control markers.
                "add_special": True,
                "parse_special": True,
            },
        )

        return result["tokens"]

    # End-to-end inference: verify -> format -> tokenize -> budget check ->
    # completion -> validate response -> return answer plus performance telemetry.
    # The RAG policy can override this low-level default generation limit.
    def generate(
        self,
        messages: list[dict],
        max_tokens: int = 128,
    ) -> dict:

        start = time.perf_counter()

        # 1. Ensure the live server configuration has been checked by this client.
        if not self._verified:
            self.verify_server()

        # 2. Prepare the complete prompt, including template and special tokens.
        # Validate the exact token sequence that will be submitted to /completion.
        prompt = self.format_messages(messages)
        token_ids = self.tokenize(prompt)

        # 3. Reserve maximum output space before any model forward pass.
        remaining = validate_budget(
            len(token_ids),
            max_tokens,
            self.context_size,
        )

        # Preparation includes verification (if needed), formatting and tokenization.
        preparation_ms = (time.perf_counter() - start) * 1000

        inference_start = time.perf_counter()

        # 4. Submit token IDs directly to avoid a separate text-tokenization path.
        # n_predict is a ceiling, not a required output length. stream=False waits
        # for the full response; return_tokens requests IDs (not exposed below).
        # Greedy generation and no cross-request prompt reuse keep benchmarks
        # comparable; within-request KV/recurrent state is still used by the runtime.
        result = self._request(
            "/completion",
            {
                "prompt": token_ids,
                "n_predict": max_tokens,
                "temperature": 0.0,
                "seed": 42,
                "stream": False,
                "cache_prompt": False,
                "return_tokens": True,
            },
        )

        inference_ms = (time.perf_counter() - inference_start) * 1000

        # 5. Reject silent truncation, prompt-count mismatches and invalid output usage.
        # Enforce runtime-reported invariants even after preflight budget validation.
        if result["truncated"]:
            raise RuntimeError("Runtime reported context truncation.")

        if result["tokens_evaluated"] != len(token_ids):
            raise RuntimeError("Runtime prompt token count mismatch.")

        # EOS may stop generation early. Zero output is allowed at this low-level API.
        generated = result["tokens_predicted"]

        if type(generated) is not int or generated < 0:
            raise RuntimeError("Invalid generated token count.")

        if generated > max_tokens:
            raise RuntimeError("Runtime exceeded generation limit.")

        # Explicit postcondition using actual generated count, not the reservation.
        if len(token_ids) + generated + CONTEXT_HEADROOM > self.context_size:
            raise RuntimeError("Runtime exceeded context capacity.")

        # 6. Expose the validated answer and diagnostics; a limit stop can still
        # mean an incomplete answer even when all context checks passed.
        return {
            "answer": result["content"],
            "prompt_tokens": len(token_ids),
            "generated_tokens": generated,
            "reserved_output_tokens": max_tokens,
            "context_size": self.context_size,
            # Remaining capacity after reserving max_tokens, not actual output length.
            "remaining_budget": remaining,
            "context_headroom": CONTEXT_HEADROOM,
            "stop_type": result["stop_type"],
            "truncated": result["truncated"],
            "preparation_ms": preparation_ms,
            "inference_request_ms": inference_ms,
            "total_latency_ms": (time.perf_counter() - start) * 1000,
            # Native prefill/decode timings complement Python wall-clock measurements.
            "runtime_timings": result["timings"],
        }
