"""One greedy Marian call per actual classroom answer, no source truncation."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from wassermark.encoders import Translator
from .author import plans, realise, PEER


LIMIT = 448
VIEWS = ('A', 'B', 'RU', 'BACK')


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def translate(texts, folder, cache):
    import torch

    hashes = {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
    tag = hashlib.sha256(json.dumps([texts, hashes, LIMIT], ensure_ascii=False).encode()).hexdigest()
    if cache.exists():
        data = json.loads(cache.read_text())
        if data['source'] != tag:
            raise ValueError('incompatible cached transforms')
        return data
    start = time.process_time()
    model = Translator(folder)
    tokenizer = model.tokenizer
    network = model.net
    rows = []
    with torch.inference_mode():
        for i, text in enumerate(texts):
            x = tokenizer([text], truncation=False, return_tensors='pt')
            size = int(x.input_ids.shape[1])
            row = dict(i=i, source_tokens=size, output_tokens=0, status='ok', text='')
            if not text:
                row['status'] = 'empty input'
            elif size > network.config.max_position_embeddings:
                row['status'] = 'long input'
            else:
                ids = network.generate(**x, do_sample=False, num_beams=1, max_new_tokens=LIMIT)
                row['output_tokens'] = int(ids.shape[1]-1)
                if int(ids[0, -1]) != tokenizer.eos_token_id or row['output_tokens'] == LIMIT:
                    row['status'] = 'truncated or forced EOS'
                else:
                    row['text'] = tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()
                    if not row['text']:
                        row['status'] = 'empty output'
            rows.append(row)
            if (i+1) % 4 == 0:
                print(folder.name, i+1, len(texts), 'CPU %.1fs' % (time.process_time()-start), flush=True)
    data = dict(source=tag, files=hashes, rows=rows, cpu_s=time.process_time()-start)
    cache.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    return data


def write_audit(views, folder):
    ids = (0, 1, 11, 12, 22, 23)
    pairs = [(view, i) for view in VIEWS for i in ids]
    rng = np.random.default_rng(220755)
    rng.shuffle(pairs)
    audit = [dict(id=j, text=views[v][i]) for j, (v, i) in enumerate(pairs)]
    folder.mkdir(exist_ok=True)
    (folder/'input.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n')
    (folder/'layout.json').write_text(json.dumps(pairs, indent=2)+'\n')


def run(models, work):
    work.mkdir(parents=True, exist_ok=True)
    using = plans()
    views = {name: [realise(x, name) for x in using] for name in ('A', 'B')}
    registry = {}
    for pair, src, dest in [('en-ru', 'A', 'RU'), ('ru-en', 'RU', 'BACK')]:
        result = translate(views[src], models/pair, work/(pair+'.json'))
        views[dest] = [row['text'] for row in result['rows']]
        registry[pair] = dict(source=result['source'], files=result['files'], cpu_s=result['cpu_s'],
                              source_max=max(row['source_tokens'] for row in result['rows']),
                              output_max=max(row['output_tokens'] for row in result['rows']),
                              failures=[(r['i'], r['status']) for r in result['rows'] if r['status'] != 'ok'])
        print(pair, 'failures', registry[pair]['failures'], flush=True)
        gc.collect()
    external = json.loads(Path(__file__).with_name('external.json').read_text())
    if tuple(r['id'] for r in external) != PEER:
        raise ValueError('external examples changed')
    views['EXT'] = [r['text'] for r in external]
    (work/'views.json').write_text(json.dumps(views, ensure_ascii=False, indent=2)+'\n')
    (work/'transform.json').write_text(json.dumps(registry, indent=2)+'\n')
    write_audit(views, work/'audit')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', type=Path)
    parser.add_argument('work', type=Path)
    run(**vars(parser.parse_args()))
