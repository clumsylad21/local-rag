"""Explicit online setup only; runtime itself never downloads anything."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen, Request
import shutil
import tempfile
from src.embeddings import ARTIFACTS, REPO, REVISION, MODEL_DIR, MODEL_SHA256, sha_file, verify_artifacts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    p.add_argument('--check', action='store_true', help='Offline integrity check')
    args = p.parse_args()
    root = args.model_dir
    if root.exists() or args.check:
        verify_artifacts(root)
        print('PASS: pinned local embedding artifacts verified')
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        staged = Path(tmp) / 'model'
        staged.mkdir()
        for name, remote in ARTIFACTS.items():
            url = f'https://huggingface.co/{REPO}/resolve/{REVISION}/{remote}'
            print('Downloading', remote, flush=True)
            with urlopen(Request(url, headers={'User-Agent':'local-rag-model-setup/1.0'}), timeout=120) as response, (staged/name).open('xb') as out:
                shutil.copyfileobj(response, out, length=1024*1024)
        hashes = {name:sha_file(staged/name) for name in ARTIFACTS}
        if hashes['model.onnx'] != MODEL_SHA256:
            raise ValueError('Official model SHA-256 mismatch')
        (staged/'manifest.json').write_text(json.dumps({'repo':REPO,'revision':REVISION,'files':hashes}, indent=2)+'\n', encoding='utf-8')
        verify_artifacts(staged)
        staged.rename(root)
    print('PASS: downloaded and verified', root)

if __name__ == '__main__':
    main()
