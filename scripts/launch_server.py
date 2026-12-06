"""Start the pinned local llama.cpp server; Ctrl+C to stop."""
import argparse
import subprocess
from pathlib import Path

# Anchor all runtime/model paths to the project checkout (two levels above this file).
ROOT = Path(__file__).resolve().parents[1]


# Entry point: validate local artifacts, build backend-specific CLI arguments,
# and launch llama.cpp in a separate process. Python does not execute the model.
def main():
    # 1. Select the inference backend; Vulkan is the default on the Intel iGPU.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['vulkan', 'cpu'], default='vulkan')
    args = parser.parse_args()
    # Resolve local artifacts from the repository root, not the caller's working directory.
    exe = ROOT / 'runtime' / 'llama-server.exe'
    model = ROOT / 'models' / 'Qwen3.5-2B-Q4_K_M.gguf'
    # 2. Fail before launching if either the native executable or model is missing.
    for path in (exe, model):
        if not path.is_file():
            parser.error(f'Missing local artifact: {path}')
    # 3. Build shared runtime arguments. Loopback keeps the HTTP service local.
    # The 5888-token context is below the assignment's 6000-token ceiling.
    # --fit off prevents automatic fitting; --reasoning off disables reasoning handling.
    # Threads: 6 for generation, 10 for batch processing; batch/ubatch: 512/128.
    # Batch sizes control prompt processing granularity, not context capacity.
    # One local slot with a fixed context; disable context shifting and extra RAM
    # prompt caching so the application controls budgeting and benchmark conditions.
    command = [str(exe), '--model', str(model), '--host', '127.0.0.1',
               '--port', '8080', '--ctx-size', '5888', '--parallel', '1',
               '--fit', 'off', '--no-context-shift', '--cache-ram', '0',
               '--reasoning', 'off', '--threads', '6', '--threads-batch', '10',
               '--batch-size', '512', '--ubatch-size', '128', '-lv', '4']
    # 4. Append CPU or Vulkan flags to the common configuration.
    # Backend selection changes device placement, not the model or HTTP interface.
    # CPU is a manual fallback; 99 requests offload of all eligible layers.
    if args.backend == 'cpu':
        command += ['--device', 'none', '--n-gpu-layers', '0', '--no-op-offload']
    else:
        command += ['--device', 'Vulkan0', '--n-gpu-layers', '99', '--op-offload']
    # 5. Keep the server running in this terminal; the RAG client runs separately.
    print(f'Starting {args.backend} backend on 127.0.0.1:8080', flush=True)
    try:
        # Run the native server as a child process and propagate its exit status.
        return subprocess.call(command, cwd=ROOT)
    except KeyboardInterrupt:
        return 130


# Execute only as an entry point, not when another module imports this file.
if __name__ == '__main__':
    raise SystemExit(main())
