"""Start the pinned local llama.cpp server; Ctrl+C to stop."""
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['vulkan', 'cpu'], default='vulkan')
    args = parser.parse_args()
    exe = ROOT / 'runtime' / 'llama-server.exe'
    model = ROOT / 'models' / 'Qwen3.5-2B-Q4_K_M.gguf'
    for path in (exe, model):
        if not path.is_file():
            parser.error(f'Missing local artifact: {path}')
    command = [str(exe), '--model', str(model), '--host', '127.0.0.1',
               '--port', '8080', '--ctx-size', '5888', '--parallel', '1',
               '--fit', 'off', '--no-context-shift', '--cache-ram', '0',
               '--reasoning', 'off', '--threads', '6', '--threads-batch', '10',
               '--batch-size', '512', '--ubatch-size', '128', '-lv', '4']
    if args.backend == 'cpu':
        command += ['--device', 'none', '--n-gpu-layers', '0', '--no-op-offload']
    else:
        command += ['--device', 'Vulkan0', '--n-gpu-layers', '99', '--op-offload']
    print(f'Starting {args.backend} backend on 127.0.0.1:8080', flush=True)
    try:
        return subprocess.call(command, cwd=ROOT)
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
