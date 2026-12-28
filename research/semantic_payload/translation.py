"""Model translation transfer, paired on the exact frozen English answers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from wassermark.minilm import MiniLM
from .aliases import book, conditional_rs, fast_board
from .alias_edit import digest
from .alias_prepare import Memo, SEEDS
from .alias_report import decision, RS_SEED, summarize
from .reader import canonical, costs, Evidence, vocab


SOURCE_HASH = 'c1692ad3a45e4828aafb6d249e9c940896e0079666642ebcbae3bd5f69c72fd7'


def run(model, work, source, translated, dest):
    if digest(source) != SOURCE_HASH:
        raise ValueError('wrong source packet')
    inputs = json.loads(source.read_text())
    output = json.loads(translated.read_text())
    keys = json.loads((work/'language_ids.json').read_text())
    release = json.loads((work/'edited.json').read_text())
    info = json.loads((work/'chosen.json').read_text())['groups']
    if (len(inputs) != 12 or len(keys) != 12 or len(set(keys)) != 12
            or [item['id'] for item in output] != list(range(12))):
        raise ValueError('expected 12 translations, each matched once')
    for i, key in enumerate(keys):
        if release[key]['A'] != inputs[i]['text']:
            raise ValueError('changed original')
    start = time.process_time()
    reader = Evidence(Memo(MiniLM(model)))
    with np.load(work/'scores.npz') as data:
        prior = {k: data[k] for k in data.files}
    reports = {}
    terms, lengths = {}, {}
    names, _ = vocab()
    for i, (row, key) in enumerate(zip(output, keys, strict=True)):
        j, slot = map(int, key.split('-'))
        source_row = info[j]
        if source_row['selection']['Pair8'] != slot:
            raise ValueError('changed release')
        plan = source_row['plans'][slot]
        actual = reader.read(row['text'])
        for view in ('A','PAWS','DE','RU'):
            text = row['text'] if view == 'RU' else release[key][view]
            lengths.setdefault(view, []).append(len(canonical(text).split()))
            grids = {}
            for feature in ('semantic', 'lex'):
                value = costs(actual[feature]) if view == 'RU' else prior[key+'_'+view+'_'+feature]
                grids[feature] = fast_board(value)
            ok = bool(canonical(text))
            matched = (grids['semantic'].costs.argmin(axis=1) == plan) & ok
            terms.setdefault(view, []).append(matched)
            for bits in (8,16):
                msg = source_row['short' if bits == 8 else 'long']
                active = book(source_row['seed'], bits)
                variants = [('Pair8', 'semantic', active)]
                if view == 'RU':
                    rng = np.random.default_rng([RS_SEED, j, bits, 8])
                    shifted = conditional_rs(bits, msg, active.own(msg), rng)
                    variants.extend([('Pair8_rs', 'semantic', shifted),
                                     ('Pair8_lex', 'lex', active)])
                for label, feat, used in variants:
                    item = decision(grids[feat], used, j, msg, bits, ok, {})
                    reports.setdefault(f'{bits}/{label}/{view}', []).append(item)
        print(i, 'CPU', round(time.process_time()-start,1), flush=True)
    by_role = {}
    for view, arr in terms.items():
        by_role[view] = dict(zip(names, np.sum(arr, axis=0).tolist(), strict=True))
    data = dict(protocol='5b23190', seeds=SEEDS, source=digest(source),
                render=digest(translated), keys=keys, summary=summarize(reports),
                nearest_role=by_role, rounded_cost_ties='first symbol',
                words=lengths, cpu_s=time.process_time()-start)
    dest.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'work', 'source', 'translated', 'dest'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
