"""Generate channels for the independently frozen Russian editing choices."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

from research.meaning_prior.prepare import load_corpus, t5_transform
from wassermark.encoders import Translator, batches
from .editor import EDITS, unpack

FROZEN = '0a68b1643fdca1db377a5b0583761f294df63d554c8854560dab4a5a07c47c6b'


def load(path):
    return json.loads(path.read_text())['data']


def fill(phrases, args, kind):
    import torch
    from research.rewriting.generate import Paraphraser

    name = f'ru-{kind}.json'
    path = args.cache / name
    start, cpu = time.perf_counter(), time.process_time()
    if path.exists():
        return
    if kind in ('back', 'de'):
        mt = load(args.cache / 'ru-mt.json')
        phrases = list(dict.fromkeys(mt[s] for s in phrases))
    known = load(args.joint / name)
    data = {t: known[t] for t in phrases if t in known}
    missed = [t for t in phrases if t not in known]
    print(kind, len(phrases), 'missing', len(missed), flush=True)
    if kind == 'rephrase':
        model = Paraphraser(args.models / 'ru-t5', 'ru')
        torch.ao.quantization.quantize_dynamic(model.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    else:
        task = {'mt':'ru-en', 'beam':'ru-en', 'back':'en-ru', 'de':'en-de'}[kind]
        model = Translator(args.models / task)
    for _, batch in batches(missed, 12):
        outputs = (t5_transform(model, batch) if kind == 'rephrase' else
                   model.translate(batch, batch_size=12, max_new_tokens=160,
                                   beams=3 if kind == 'beam' else 1))
        data.update(zip(batch, outputs, strict=True))
        print(kind, len(data), round(time.perf_counter()-start, 2), flush=True)
    record = dict(data=data, missing=len(missed), seconds=time.perf_counter()-start,
                  cpu_seconds=time.process_time()-cpu)
    path.write_text(json.dumps(record, ensure_ascii=False))
    print(path, len(data), record['seconds'], record['cpu_seconds'], flush=True)


def main():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'models', 'joint', 'cache'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    if hashlib.sha256(EDITS.read_bytes()).hexdigest() != FROZEN:
        raise ValueError('Different S89-E article deltas')
    edits = unpack(load_corpus(args.corpus))
    phrases = list(dict.fromkeys(t for rows in edits.values() for group in rows for t in group))
    for kind in ('mt', 'beam', 'back', 'rephrase', 'de'):
        fill(phrases, args, kind)
        gc.collect()


if __name__ == '__main__':
    main()
