"""Verify pinned, public model metadata. No repository code is downloaded or run."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import requests
import sys
import time

NAME="tencent/HY-MT1.5-1.8B"
REVISION="dbad03788f49709801014c95d481a514c272ca52"
HERE=Path(__file__).parent


def pin(root):
    folder=root/NAME.split('/')[-1]
    folder.mkdir(exist_ok=True,parents=True)
    metadata=requests.get(f"https://huggingface.co/api/models/{NAME}/revision/{REVISION}?blobs=true",timeout=30)
    metadata.raise_for_status()
    doc=metadata.json()
    assert doc['sha']==REVISION and doc['gated'] is False
    files=[f for f in doc['siblings'] if f["rfilename"].endswith((".safetensors",".json","chat_template.jinja"))]
    def obtain(f):
        name=f['rfilename']
        assert '/' not in name
        if name.endswith('.safetensors'):
            return name,f['lfs']['sha256']
        for k in range(3):
            try:
                r=requests.get(f"https://huggingface.co/{NAME}/resolve/{REVISION}/{name}",timeout=80)
                r.raise_for_status()
                raw=r.content
                assert len(raw)==f['size']
                assert (hashlib.sha256(raw).hexdigest()==f['lfs']['sha256'] if 'lfs' in f else
                        hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==f["blobId"])
                (folder/name).write_bytes(raw)
                return name,hashlib.sha256(raw).hexdigest()
            except requests.RequestException:
                if k==2:
                    raise
                time.sleep(2**k)
    with ThreadPoolExecutor(max_workers=4) as pool:
        value=dict(repo=NAME,revision=REVISION,files=dict(pool.map(obtain,files)))
    (HERE/'source.json').write_text(json.dumps(value,indent=2)+"\n")
    print(folder,len(files))


if __name__=="__main__":
    pin(Path(sys.argv[1]))
