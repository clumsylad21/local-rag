"""Compare CPU and Vulkan llama.cpp on the same synthetic workloads.
Run from the local-rag root with the normal server stopped. Standard library only.
"""
import argparse
import hashlib
import json
import re
import socket
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError

from src.inference import LlamaClient, validate_budget
from scripts.context_boundary import build_prompt

ROOT = Path.cwd()
EXE = ROOT / 'runtime' / 'llama-server.exe'
MODEL = ROOT / 'models' / 'Qwen3.5-2B-Q4_K_M.gguf'
PORT = 8080
CONTEXT = 5888
OUTPUT = 32
BUILD = 'b12957-c1d374661'


def command(backend):
    args = [str(EXE), '--model', str(MODEL), '--host', '127.0.0.1',
            '--port', str(PORT), '--ctx-size', str(CONTEXT), '--parallel', '1',
            '--fit', 'off', '--no-context-shift', '--cache-ram', '0',
            '--reasoning', 'off', '--threads', '6', '--threads-batch', '10',
            '--batch-size', '512', '--ubatch-size', '128', '-lv', '4']
    if backend == 'cpu':
        return args + ['--device', 'none', '--n-gpu-layers', '0', '--no-op-offload']
    return args + ['--device', 'Vulkan0', '--n-gpu-layers', '99', '--op-offload']


def port_free():
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(('127.0.0.1', PORT)) != 0


def wait_ready(proc, client):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'Server exited with code {proc.returncode}; inspect startup log')
        try:
            health = client._request('/health')
        except (OSError, HTTPError):
            time.sleep(0.5)
            continue
        if health.get('status') == 'ok':
            return client.verify_server()
        time.sleep(0.5)
    raise TimeoutError('Server did not become ready within startup timeout')


def read_placement(path, backend):
    text = path.read_text(encoding='utf-8', errors='replace')
    text = re.sub(r'\x1b\[[0-9;]*m', '', text)
    matches = re.findall(r'offloaded\s+(\d+)/(\d+)\s+layers to GPU', text)
    if not matches:
        raise RuntimeError('Could not verify layer placement from startup log')
    offloaded, total = map(int, matches[-1])
    gpu_buffers = [line for line in text.splitlines()
                   if 'Vulkan' in line and 'buffer size' in line]
    if backend == 'cpu' and offloaded != 0:
        raise RuntimeError('CPU baseline unexpectedly offloaded layers')
    if backend == 'vulkan' and (offloaded != total or total <= 0 or not gpu_buffers):
        raise RuntimeError('Vulkan full layer offload not confirmed; inspect startup log')
    return {'offloaded_layers': offloaded, 'total_layers_reported': total,
            'vulkan_buffer_lines': gpu_buffers,
            'flash_attention_lines': [line for line in text.splitlines()
                                      if 'Flash Attention' in line]}


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def measure(client, ids):
    validate_budget(len(ids), OUTPUT, client.context_size)
    payload = {'prompt': ids, 'n_predict': OUTPUT, 'temperature': 0.0,
               'seed': 42, 'stream': False, 'cache_prompt': False,
               'return_tokens': True, 'ignore_eos': True, 'stop': []}
    start = time.perf_counter()
    raw = client._request('/completion', payload)
    elapsed = (time.perf_counter() - start) * 1000
    t = raw['timings']
    record = {'prompt_tokens': len(ids), 'generated_tokens': raw['tokens_predicted'],
              'tokens_evaluated': raw['tokens_evaluated'], 'stop_type': raw['stop_type'],
              'truncated': raw['truncated'], 'elapsed_ms': elapsed,
              'prompt_sha256': digest(ids), 'timings': t,
              'generated_token_ids': raw.get('tokens'), 'answer': raw.get('content')}
    checks = (raw['truncated'] is False and raw['tokens_evaluated'] == len(ids)
              and raw['tokens_predicted'] == OUTPUT and raw['stop_type'] == 'limit'
              and t['cache_n'] == 0 and t['prompt_n'] == len(ids)
              and t['predicted_n'] == OUTPUT)
    record['valid'] = bool(checks)
    return record


def summarize(rows):
    result = {}
    for size in sorted({r['prompt_tokens'] for r in rows}):
        group = [r for r in rows if r['prompt_tokens'] == size and r['valid']]
        if not group:
            continue
        metrics = {'prefill_tps': [r['timings']['prompt_per_second'] for r in group],
                   'decode_tps': [r['timings']['predicted_per_second'] for r in group],
                   'prefill_ms': [r['timings']['prompt_ms'] for r in group],
                   'decode_ms': [r['timings']['predicted_ms'] for r in group],
                   'request_ms': [r['elapsed_ms'] for r in group]}
        result[str(size)] = {'n': len(group), **{k: {'median': statistics.median(v),
                    'min': min(v), 'max': max(v)} for k, v in metrics.items()}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', nargs='+', type=int, default=[128, 512, 1536])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--order', choices=['cpu-first', 'vulkan-first'], default='cpu-first')
    args = parser.parse_args()
    if args.repeats < 1 or len(set(args.sizes)) != len(args.sizes) or min(args.sizes) < 64:
        parser.error('Use unique prompt sizes >=64 and positive repeat count')
    for size in args.sizes:
        validate_budget(size, OUTPUT, CONTEXT)
    if not EXE.is_file() or not MODEL.is_file():
        parser.error('Run from the local-rag root with the installed runtime and model')
    if not port_free():
        parser.error('Port 8080 already in use. Stop the existing llama-server first (Ctrl+C in its terminal).')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = ROOT / 'benchmarks' / 'raw'
    folder.mkdir(parents=True, exist_ok=True)
    outfile = folder / f'backend_benchmark_{stamp}.json'
    order = ['cpu', 'vulkan'] if args.order == 'cpu-first' else ['vulkan', 'cpu']
    report = {'timestamp_utc': stamp, 'order': order, 'sizes': args.sizes,
              'repeats': args.repeats, 'output_tokens': OUTPUT,
              'context': CONTEXT, 'ignore_eos': True, 'cache_prompt': False,
              'backends': {}}
    def save():
        outfile.write_text(json.dumps(report, indent=2), encoding='utf-8')
    reference = {}
    failed = False
    for backend in order:
        log = folder / f'backend_{backend}_{stamp}.txt'
        block = {'command': command(backend), 'log': log.name, 'rows': [], 'status': 'running'}
        report['backends'][backend] = block
        save()
        proc = None
        print(f'\n=== {backend.upper()} ===', flush=True)
        try:
            if not port_free():
                raise RuntimeError('Port 8080 unexpectedly occupied')
            with log.open('wb') as stream:
                proc = subprocess.Popen(block['command'], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                try:
                    client = LlamaClient(timeout=600.0)
                    block['server'] = wait_ready(proc, client)
                    if block['server']['runtime'] != BUILD:
                        raise RuntimeError('Unexpected runtime build')
                    block['placement'] = read_placement(log, backend)
                    print(f"Layer offload: {block['placement']['offloaded_layers']}/{block['placement']['total_layers_reported']}", flush=True)
                    ids_by_size = {}
                    for size in set(args.sizes + [128]):
                        _, ids = build_prompt(client, size)
                        if size in reference and ids != reference[size]:
                            raise RuntimeError('Token sequences differ between backends')
                        reference.setdefault(size, ids)
                        ids_by_size[size] = ids
                    print('Warmup request (excluded from medians)', flush=True)
                    block['warmup'] = measure(client, ids_by_size[128])
                    save()
                    if not block['warmup']['valid']:
                        raise RuntimeError('Warmup did not satisfy benchmark conditions')
                    for repeat in range(args.repeats):
                        # Rotate workload order identically on both backends.
                        offset = repeat % len(args.sizes)
                        for size in args.sizes[offset:] + args.sizes[:offset]:
                            print(f'  repeat {repeat + 1}/{args.repeats}, prompt {size} ...', flush=True)
                            row = measure(client, ids_by_size[size])
                            row['repeat'] = repeat + 1
                            block['rows'].append(row)
                            save()
                            if not row['valid']:
                                raise RuntimeError('Unexpected truncation, token count, stop reason or cache reuse')
                            t = row['timings']
                            print(f"    prefill {t['prompt_per_second']:.2f} tok/s | decode {t['predicted_per_second']:.2f} tok/s | request {row['elapsed_ms']:.1f} ms", flush=True)
                    block['status'] = 'pass'
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
        except KeyboardInterrupt:
            block['status'] = 'interrupted'
            block['summary'] = summarize(block['rows'])
            save()
            print(f'Partial results: {outfile}', flush=True)
            return 130
        except Exception as exc:
            failed = True
            block['status'] = 'error'
            block['error'] = f'{type(exc).__name__}: {exc}'
            if isinstance(exc, HTTPError):
                try:
                    block['http_body'] = exc.read().decode('utf-8', errors='replace')
                except Exception:
                    pass
            print(f"ERROR: {block['error']}\nInspect {log}", flush=True)
        finally:
            block['summary'] = summarize(block['rows'])
            save()
        # Give the previous process time to release resources; no cooling guarantee.
        time.sleep(2)
    cpu = report['backends'].get('cpu', {})
    gpu = report['backends'].get('vulkan', {})
    comparison = {}
    if cpu.get('status') == gpu.get('status') == 'pass':
        print('\nPrompt | CPU prefill | GPU prefill | CPU decode | GPU decode | CPU ms | GPU ms | speedup', flush=True)
        for size in args.sizes:
            a, b = cpu['summary'][str(size)], gpu['summary'][str(size)]
            am = a['request_ms']['median']; bm = b['request_ms']['median']
            speedup = am / bm
            comparison[str(size)] = {'cpu_over_vulkan_latency_speedup': speedup}
            print(f"{size:6} | {a['prefill_tps']['median']:11.2f} | {b['prefill_tps']['median']:11.2f} | {a['decode_tps']['median']:10.2f} | {b['decode_tps']['median']:10.2f} | {am:6.1f} | {bm:6.1f} | {speedup:.2f}x", flush=True)
    report['comparison'] = comparison
    save()
    print(f'\nSaved results: {outfile}\nBoth benchmark servers have been stopped.', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
