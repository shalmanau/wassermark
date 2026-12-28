"""Cache independent human ASSET alternatives and their Marian translations."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

from wassermark.encoders import MiniEncoder, Translator, map_unique

SHA = "c1a7c5589867ccdb9a3b2af55c9a4c1d732f795a32496db3afc2a1f2eec0ab0b"
URL = ("https://huggingface.co/datasets/facebook/asset/resolve/"
       "c7f2fa4bae55ae656091805d4416c1374582bb4e/simplification/validation-00000-of-00001.parquet")


def prepare(src, dest, enc, trans, device):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        import requests
        src.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        src.write_bytes(response.content)
    assert hashlib.sha256(src.read_bytes()).hexdigest() == SHA
    rows = pq.read_table(src, use_threads=False).slice(0, 480).to_pylist()
    texts = [s for row in rows for s in row["simplifications"][:4]]
    assert len(texts) == 1920
    start = time.perf_counter()
    translation = Translator(trans, device=device)
    translated = map_unique(texts, lambda t: translation.translate(t, batch_size=32))
    dest.with_suffix(".json").write_text(json.dumps({"en": texts,"de": translated}, ensure_ascii=False))
    print("Translated", len(set(texts)), "unique strings in", time.perf_counter()-start, flush=True)
    del translation
    encoder = MiniEncoder(enc, device=device)
    features = {}
    for lang, items in (("en", texts), ("de", translated)):
        x = np.asarray(map_unique(items, encoder.encode)).reshape(40, 12, 4, -1)
        assert np.allclose(np.linalg.norm(x, axis=-1), 1.0, atol=1e-5)
        features[lang] = x
        print(lang, x.shape, "elapsed", time.perf_counter()-start, flush=True)
    np.savez(dest, **features)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--translator", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    from wassermark.encoders import MINILM, OPUS_DE
    prepare(args.source, args.dest, args.encoder or MINILM, args.translator or OPUS_DE, args.device)
