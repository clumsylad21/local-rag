"""Explicit online setup; subsequent runtime is offline-only."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen
from src.reranker import ARTIFACTS, REPO, REVISION, MODEL_DIR, MODEL_SHA256, verify_artifacts
from src.embeddings import sha_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,default=MODEL_DIR)
    p.add_argument('--check',action='store_true')
    a=p.parse_args(); root=a.model_dir
    if a.check or root.exists():
        verify_artifacts(root)
        print('PASS: pinned cross-encoder artifacts verified')
        return
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        staged=Path(temp)/'model'; staged.mkdir()
        for name,remote in ARTIFACTS.items():
            print('Downloading',remote,flush=True)
            url=f'https://huggingface.co/{REPO}/resolve/{REVISION}/{remote}'
            with urlopen(Request(url,headers={'User-Agent':'local-rag-model-setup/1.0'}),timeout=120) as response, (staged/name).open('xb') as out:
                shutil.copyfileobj(response,out,length=1024*1024)
        hashes={name:sha_file(staged/name) for name in ARTIFACTS}
        if hashes['model.onnx'] != MODEL_SHA256:
            raise ValueError('Official ONNX model hash mismatch')
        (staged/'manifest.json').write_text(json.dumps({'repo':REPO,'revision':REVISION,'files':hashes},indent=2)+'\n',encoding='utf-8')
        verify_artifacts(staged)
        staged.rename(root)
    print('PASS: pinned cross-encoder downloaded',root)

if __name__=='__main__': main()
