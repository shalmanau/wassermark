"""Download strictly pinned public model assets to an external directory."""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

PRIMARY = json.loads(Path(__file__).with_name("sources.json").read_text())
MODELS = PRIMARY | json.loads(Path(__file__).with_name("float.json").read_text())


def verify(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    if "sha256" in item:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == item["sha256"]
    return hashlib.sha1(f"blob {item['size']}\0".encode() + path.read_bytes()).hexdigest() == item["blobId"]


def fetch(root, name):
    model = MODELS[name]
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    for item in model["files"]:
        remote = item["rfilename"]
        path = out / Path(remote).name
        if verify(path, item):
            continue
        tmp = path.with_suffix(".temp")
        url = f"https://huggingface.co/{model['model']}/resolve/{model['commit']}/{remote}"
        for tag in ("", "?download=true", "?download=1", "?raw=true"):
            try:
                with requests.get(url + tag, timeout=100, stream=True) as response:
                    if not response.ok:
                        print(name, remote, response.status_code, flush=True)
                        continue
                    with tmp.open("wb") as file:
                        for chunk in response.iter_content(2**19):
                            file.write(chunk)
                if verify(tmp, item):
                    tmp.replace(path)
                    print(name, remote, item["size"], flush=True)
                    break
            except requests.RequestException as exc:
                print(name, remote, type(exc).__name__, flush=True)
        else:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Unable to obtain verified {name}/{remote}")


if __name__ == "__main__":
    import sys

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda name: fetch(Path(sys.argv[1]), name), sys.argv[2:] or PRIMARY))
