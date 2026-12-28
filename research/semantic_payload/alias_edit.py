"""Fixed sentence transformations. The rewrite functions receive only text."""
from __future__ import annotations

import argparse
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import time

import numpy as np

from research.rewriting.generate import Paraphraser, split
from wassermark.encoders import Translator, batches
from .reader import canonical


def words(s):
    return canonical(s).split()


def distance(a, b):
    """Levenshtein on canonical word sequences, unit insertion/deletion/change."""
    if len(a) > len(b):
        return distance(b, a)
    prev = list(range(len(a)+1))
    for j, t in enumerate(b, 1):
        curr = [j]
        for i, w in enumerate(a, 1):
            curr.append(min(prev[i]+1, curr[-1]+1, prev[i-1]+int(w != t)))
        prev = curr
    return prev[-1]


def light(original, changed):
    if len(original) != len(changed):
        raise ValueError('missing sentence')
    base = words(' '.join(original))
    kept = list(original)
    for i, suggestion in enumerate(changed):
        trial = list(kept)
        trial[i] = suggestion
        if 100*distance(base, words(' '.join(trial))) <= 15*len(base):
            kept = trial
    return ' '.join(kept)


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def memory_ok():
    cgroup = Path('/sys/fs/cgroup/memory.stat')
    if not cgroup.exists():
        return True
    stats = dict(line.split() for line in cgroup.read_text().splitlines())
    return int(stats['anon']) < 11*1024**3


def transform(sentences, models, work, mode):
    import torch

    if mode not in ('PAWS', 'DE'):
        raise ValueError('bad mode')
    torch.set_num_threads(1)
    start, wall = time.process_time(), time.monotonic()
    path = work/(mode+'.jsonl')
    if path.exists():
        data = [json.loads(row) for row in path.read_text().splitlines()]
        lookup = {row['source']: row['text'] for row in data}
    else:
        lookup = {}
    pending = list(dict.fromkeys(t for t in sentences if t not in lookup))
    if mode == 'PAWS':
        folder, bs = models/'paws-t5', 8
    else:
        folder, bs = models/'en-de', 16
    weights = {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
    print(mode, 'pending', len(pending), flush=True)
    if pending:
        if mode == 'PAWS':
            if not memory_ok():
                raise RuntimeError('other experiments still need memory. Resume after they finish.')
            model = Paraphraser(folder, 'en')
            fn = model.transform
        else:
            model = Translator(folder)
            fn = model.translate
        with path.open('a') as dest:
            for i, (_, batch) in enumerate(batches(pending, bs)):
                out = fn(batch)
                for source, text in zip(batch, out, strict=True):
                    dest.write(json.dumps(dict(source=source, text=text), ensure_ascii=False)+'\n')
                    lookup[source] = text
                dest.flush()
                if i % 4 == 0:
                    print(mode, len(lookup), 'CPU', round(time.process_time()-start, 2), flush=True)
        del fn, model
        gc.collect()
    stats = dict(cpu_s=time.process_time()-start, wall_s=time.monotonic()-wall,
                 processed=len(pending), weights=weights,
                 blank=sum(not lookup[s].strip() for s in set(sentences)))
    return {s: lookup[s] for s in sentences}, stats


def audit(edited, groups, work):
    """Freeze four blocks, hiding the key and outcome from the quality reader."""
    dest = work/'blind'
    dest.mkdir(exist_ok=True)
    rng = np.random.default_rng(221743)
    groups_chosen = rng.choice(len(groups), 4, replace=False)
    mapping = []
    for group in groups_chosen:
        i = int(group)
        key = f"{i}-{groups[i]['selection']['Pair8']}"
        mapping.extend((key, view) for view in ('A', 'PAWS', 'DE'))
    rng.shuffle(mapping)
    pack = [dict(id=i, text=edited[key][view]) for i, (key, view) in enumerate(mapping)]
    (dest/'input.json').write_text(json.dumps(pack, indent=2, ensure_ascii=False)+'\n')
    shutil.copyfile(Path(__file__).with_name('RUBRIC.md'), dest/'RUBRIC.md')
    (work/'correspondence.json').write_text(json.dumps(mapping, indent=2)+'\n')


def run(models, work):
    cache = work/'chosen.json'
    groups = json.loads(cache.read_text())['groups']
    originals = {k: v for row in groups for k, v in row['release'].items()}
    segmented = {k: split(text) for k, text in originals.items()}
    for key, sents in segmented.items():
        if words(' '.join(sents)) != words(originals[key]):
            raise ValueError('sentence splitting lost material')
    all_sentences = [s for row in segmented.values() for s in row]
    meta = dict(source=digest(cache), n=len(originals), sentences=len(all_sentences),
                distinct=len(set(all_sentences)),
                versions={m: version(m) for m in ['torch', 'transformers', 'sentencepiece']})
    tables = {}
    for mode in ('DE', 'PAWS'):
        tables[mode], meta[mode] = transform(all_sentences, models, work, mode)
    processed = {}
    for key, source in originals.items():
        views = dict(A=source)
        for mode, lookup in tables.items():
            output = [lookup[s] for s in segmented[key]]
            views[mode] = ' '.join(output)
            if mode == 'PAWS':
                views['Light15'] = light(segmented[key], output)
        processed[key] = views
    (work/'edited.json').write_text(json.dumps(processed, indent=2, ensure_ascii=False)+'\n')
    (work/'edit_meta.json').write_text(json.dumps(meta, indent=2)+'\n')
    audit(processed, groups, work)
    print('blind review ready', work/'blind', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', type=Path)
    parser.add_argument('work', type=Path)
    run(**vars(parser.parse_args()))
