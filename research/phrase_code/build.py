"""Generate candidate lattices for the P6a feasibility screen, outside Git."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

from research.lexical.coverage import hc3
from wassermark.lexical import lexical_slots
from wassermark.wordcode import lexical_text, words

BOUNDARY = re.compile(r'(?<=[.!?…])\s+(?=[А-ЯЁA-Z«“])')


def phrases(text):
    return [s for s in BOUNDARY.split(text.strip()) if s]


def rows(live, hc):
    if live is not None:
        for name in ('ar-1', 'ar-0', 'ar4-1', 'ar4-0', 'fast-1', 'fast-0'):
            content = json.loads((live / f'{name}.json').read_text())
            yield name, 'ru' if name.endswith('1') else 'en', content['answer']['text']
    data, indices = hc3(hc)
    n = 0
    for i, t in zip(indices, data['chat'], strict=True):
        s = phrases(t)
        if 3 <= len(s) <= 6 and all(4 <= len(words(f)) <= 32 for f in s):
            yield f'hc-{i:05d}', 'ru', t
            n += 1
            if n == 8:
                return
    raise ValueError(f'Too few HC3-ru examples ({n})')


def variants(s, lang, mt, encoder, cancelled=lambda:False, k=12):
    from wassermark.lattice_mt import _surface_ok, _near
    result = [dict(text=s, via='original', cost=0., cos=1.)]
    if not 4 <= len(words(s)) <= 32:
        return result
    v = encoder.encode(s)
    seen = {lexical_text(s)}
    def add(text, via, rank):
        if cancelled():
            raise RuntimeError('cancelled')
        normalized = lexical_text(text)
        if (not normalized or normalized in seen or not _surface_ok(s, text, lang)
                or not _near(s, text, True)):
            return
        seen.add(normalized)
        cos = float(encoder.encode(text) @ v)
        if cos >= .88:
            result.append(dict(text=text, via=via, cos=cos, cost=1. + 10*max(0., 1.-cos)+rank/50))
    if lang == 'ru':
        for slot in lexical_slots(s):
            for j, t in enumerate(slot.choices):
                if j != slot.current and len(result) <= 6:
                    add(s[:slot.start]+t+s[slot.end:], 'lex', len(result))
    try:
        candidates = mt.candidates(s, source=lang, target=lang, k=k, cancelled=cancelled)
    except ValueError:
        candidates = [s]
    for j, t in enumerate(candidates):
        add(t, 'mt', j)
    return result


def build(models, encoder, hc, out, live=None):
    from wassermark.lattice_mt import LatticeMT
    from wassermark.minilm import MiniLM
    import torch

    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    data = list(rows(live, hc))
    print('documents', len(data), flush=True)
    enc = MiniLM(encoder)
    mt = LatticeMT(models)
    for name, lang, text in data:
        file = out / (name+'.json')
        sig = hashlib.sha256(text.encode()).hexdigest()
        if file.exists():
            if json.loads(file.read_text())['sha256'] != sig:
                raise ValueError('input changed')
            continue
        t0, c0 = time.perf_counter(), time.process_time()
        parts = phrases(text)
        if lexical_text(' '.join(parts)) != lexical_text(text):
            raise ValueError('bad segmentation')
        lattice = [variants(part, lang, mt, enc) for part in parts]
        row = dict(name=name, language=lang, sha256=sig, lattice=lattice,
                   cpu=time.process_time()-c0, wall=time.perf_counter()-t0)
        tmp = file.with_suffix('.tmp')
        tmp.write_text(json.dumps(row, ensure_ascii=False))
        tmp.replace(file)
        print(name, lang, list(map(len,lattice)), 'CPU',round(row['cpu'],2),
              'wall',round(row['wall'],2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('models', 'encoder', 'hc', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--live', type=Path)
    build(**vars(p.parse_args()))
