"""Live llama.cpp context-boundary probe. Run from repository root.

No production files are modified. EOS is ignored only for synthetic runtime
probes so that early natural termination cannot hide a context-limit issue.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from src.inference import LlamaClient, ContextBudgetError, validate_budget, CONTEXT_HEADROOM

OUTPUT_TOKENS = 32


def build_prompt(client, target):
    """Find a real chat prompt with exactly target model tokens."""
    def messages(n):
        return [
            {"role": "system", "content": "You are a concise technical assistant."},
            {"role": "user", "content": "Synthetic filler:" + " data" * n
             + "\nIgnore the filler. Write the word hello repeatedly."},
        ]

    n = 0
    seen = set()
    for _ in range(20):
        msg = messages(n)
        ids = client.tokenize(client.format_messages(msg))
        if len(ids) == target:
            return msg, ids
        seen.add(n)
        n = max(0, n + target - len(ids))
        if n in seen:
            break
    raise RuntimeError(f"Could not construct exactly {target} tokens")


def probe_overflow(client, target):
    messages, ids = build_prompt(client, target)
    endpoints = []
    real_request = client._request

    def observe(endpoint, payload=None):
        endpoints.append(endpoint)
        if endpoint == "/completion":
            raise AssertionError("Overflow unexpectedly reached completion endpoint")
        return real_request(endpoint, payload)

    with patch.object(client, "_request", side_effect=observe):
        try:
            client.generate(messages, max_tokens=OUTPUT_TOKENS)
        except ContextBudgetError as exc:
            return {"status": "pass", "prompt_tokens": len(ids),
                    "reserved_output_tokens": OUTPUT_TOKENS,
                    "completion_called": "/completion" in endpoints,
                    "reason": str(exc), "endpoints": endpoints}
    raise AssertionError("Oversized prompt was not rejected")


def probe_runtime(client, target):
    _, ids = build_prompt(client, target)
    remaining = validate_budget(len(ids), OUTPUT_TOKENS, client.context_size)
    payload = {"prompt": ids, "n_predict": OUTPUT_TOKENS,
               "temperature": 0.0, "seed": 42, "stream": False,
               "cache_prompt": False, "return_tokens": True,
               "ignore_eos": True, "stop": []}
    start = time.perf_counter()
    raw = client._request("/completion", payload)
    generated = raw["tokens_predicted"]
    evaluated = raw["tokens_evaluated"]
    safe = (raw["truncated"] is False and evaluated == len(ids)
            and type(generated) is int and 0 <= generated <= OUTPUT_TOKENS
            and evaluated + generated + CONTEXT_HEADROOM <= client.context_size)
    stop = raw.get("stop_type")
    if not safe:
        status = "fail"
    elif generated == OUTPUT_TOKENS and stop == "limit":
        status = "pass"
    elif generated == OUTPUT_TOKENS - 1 and stop == "limit" and remaining == 0:
        status = "possible_one_token_headroom"
    else:
        status = "inconclusive"
    return {"status": status, "prompt_tokens": len(ids),
            "reserved_output_tokens": OUTPUT_TOKENS,
            "remaining_budget": remaining, "tokens_evaluated": evaluated,
            "tokens_generated": generated, "stop_type": stop,
            "truncated": raw["truncated"], "safety_checks_passed": safe,
            "ignore_eos": True, "elapsed_ms": (time.perf_counter()-start)*1000,
            "runtime_timings": raw.get("timings"), "raw_response": raw}


def main():
    client = LlamaClient(timeout=600.0)
    info = client.verify_server()
    ctx = info["context_size"]
    if ctx != 5888 or info["slots"] != 1:
        raise RuntimeError("Expected the current single-slot 5888-token configuration")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path("benchmarks/raw") / f"context_boundary_{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"server": info, "timestamp_utc": stamp, "cases": {}}
    report["context_headroom"] = CONTEXT_HEADROOM
    cases = [("physical_overflow", ctx-OUTPUT_TOKENS+1, probe_overflow),
             ("physical_boundary_rejected", ctx-OUTPUT_TOKENS, probe_overflow),
             ("usable_boundary", ctx-OUTPUT_TOKENS-CONTEXT_HEADROOM, probe_runtime)]
    for name, target, probe in cases:
        print(f"\n{name}: {target} input + {OUTPUT_TOKENS} reserved output = {target+OUTPUT_TOKENS}", flush=True)
        try:
            result = probe(client, target)
        except Exception as exc:
            result = {"status": "error", "prompt_tokens_target": target,
                      "error_type": type(exc).__name__, "error": str(exc)}
            # Preserve server-side HTTP diagnostics, when available.
            if hasattr(exc, "read"):
                try:
                    result["http_body"] = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
        report["cases"][name] = result
        summary = {k: v for k, v in result.items() if k != "raw_response"}
        print(json.dumps(summary, indent=2), flush=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        # Do not send more requests after a server error or failed safety check.
        if result["status"] in {"error", "fail"}:
            break
    print(f"\nSaved results: {output}")
    statuses = [r["status"] for r in report["cases"].values()]
    if len(statuses) == 3 and all(s == "pass" for s in statuses):
        print("PASS: both invalid budgets rejected; usable-boundary probe generated the full requested output.")
        return 0
    print("Review required: see the recorded observations before changing context policy.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
