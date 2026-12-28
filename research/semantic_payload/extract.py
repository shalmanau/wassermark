"""Create only numerical evidence caches. The reader never sees the source plan."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from research.prose_accumulation.corpus import HASHES, PILOT, pathname, plain
from wassermark.minilm import MiniLM
from .reader import Evidence


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def negative(source):
    path = pathname(source, 'gpt3')
    if digest(path) != HASHES['gpt3']:
        raise ValueError('SEFD corpus mismatch')
    with path.open() as stream:
        return [plain(json.loads(line)['gen_completion']) for i, line in enumerate(stream) if i in PILOT]


def run(model, source, work):
    start = time.process_time()
    extractor = Evidence(MiniLM(model))
    print('encoder and labels %.2fs' % (time.process_time()-start), flush=True)
    views = json.loads((work/'views.json').read_text())
    views['NULL'] = negative(source)
    index = {}
    for view, texts in views.items():
        dest = work/('evidence_'+view+'.npz')
        key = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
        if dest.exists():
            with np.load(dest) as f:
                if str(f['key']) != key or str(f['reader']) != digest(Path(__file__).with_name('reader.py')):
                    raise ValueError('stale evidence')
        else:
            rows = []
            for i, text in enumerate(texts):
                rows.append(extractor.read(text))
                if (i+1) % 8 == 0:
                    print(view, i+1, len(texts), 'CPU %.1fs' % (time.process_time()-start), flush=True)
            data = {field: np.array([r[field] for r in rows]) for field in rows[0]}
            np.savez(dest, key=key, reader=digest(Path(__file__).with_name('reader.py')), **data)
        index[view] = dict(source=key, length=len(texts))
        print('completed', view, len(texts), flush=True)
    index['cpu_s'] = time.process_time()-start
    (work/'evidence.json').write_text(json.dumps(index, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('work', type=Path)
    run(**vars(parser.parse_args()))
