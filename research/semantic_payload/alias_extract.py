"""Re-read released and changed prose. The scanner sees a single full string."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time

import numpy as np

from wassermark.minilm import MiniLM
from .alias_edit import digest, distance, words
from .alias_prepare import Memo, tasks
from .author import realise
from .reader import costs, Evidence


TERMS = dict(learners=('pupil', 'pupils', 'child', 'children'),
             pair=('pair', 'pairs', 'paired'), random=('chance', 'random', 'randomly'),
             test=('test', 'tests', 'tested', 'testing'), day=('day', 'days'))
NEGATIVE = {'no', 'not', 'never', 'neither', 'nor', 'without', 'cannot', 'nothing', 'nobody'}


def compare(source, target):
    x, y = words(source), words(target)
    def count(text):
        contractions = re.findall(r"n['’]t\b", text.lower())
        return sum(t in NEGATIVE for t in words(text))+len(contractions)
    present = lambda z: {k for k, options in TERMS.items() if set(options) & set(z)}
    removed = sorted(present(x)-present(y))
    return dict(words=len(y), change=distance(x, y)/len(x), neg_change=count(target) != count(source),
                present=sorted(present(x)), removed=removed)


def run(model, work):
    start = time.process_time()
    meta = json.loads((work/'edit_meta.json').read_text())
    root = work/'chosen.json'
    if meta['source'] != digest(root):
        raise ValueError('outputs altered after freezing')
    indexed = json.loads(root.read_text())['groups']
    if [(g['seed'], g['short']) for g in indexed] != tasks():
        raise ValueError('lost or reordered examples')
    authored = np.load(work/'author.npz')
    input_data = json.loads((work/'edited.json').read_text())
    memo = Memo(MiniLM(model))
    reader = Evidence(memo)
    board_costs, info = {}, {}
    for key, edits in input_data.items():
        i, j = map(int, key.split('-'))
        source = edits['A']
        plan = indexed[i]['plans'][j]
        if source != indexed[i]['release'][key] or source != realise(plan, 'A'):
            raise ValueError('source changed')
        edits = dict(edits, B=realise(plan, 'B'))
        info[key] = {}
        for mode, text in edits.items():
            summary = compare(source, text)
            if mode == 'Light15' and summary['change'] > .15:
                raise ArithmeticError('edit budget exceeded')
            if mode in ('A', 'B'):
                for feature in ('semantic', 'lex'):
                    board_costs[key+'_'+mode+'_'+feature] = authored[mode+'_'+feature][i, j]
                summary.update(valid=True)
            else:
                hit = reader.read(text)
                for feature in ('semantic', 'lex'):
                    board_costs[key+'_'+mode+'_'+feature] = costs(hit[feature])
                summary.update(valid=hit['valid'], cpu_ms=hit['warm_ms'])
            info[key][mode] = summary
        print(key, 'CPU', round(time.process_time()-start, 1), flush=True)
    np.savez(work/'scores.npz', **board_costs)
    report = dict(edited=digest(work/'edited.json'), rows=info,
                  cache=memo.encode.cache_info()._asdict(),
                  cpu_s=time.process_time()-start)
    (work/'extract.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('work', type=Path)
    run(**vars(parser.parse_args()))
