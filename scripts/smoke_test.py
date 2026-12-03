
"""Verify local inference through our Python client."""

import json
from pathlib import Path

from src.inference import LlamaClient


def main():
    client = LlamaClient()

    print("Verifying inference server...")
    print(json.dumps(client.verify_server(), indent=2))

    messages = [
        {
            "role": "system",
            "content": "You are a concise technical assistant.",
        },
        {
            "role": "user",
            "content": (
                "Explain the difference between RAM and VRAM "
                "in three sentences."
            ),
        },
    ]

    result = client.generate(messages, max_tokens=128)

    print("\nInference result:")
    print(json.dumps(result, indent=2))

    output = Path("benchmarks/raw/python_smoke_test.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(f"\nResult saved to {output}")


if __name__ == "__main__":
    main()
