"""Fresh hidden teams. Exactly one grader per paragraph, no own composition."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from .review import RUBRIC, save, HERE, topics, _fold
from .derived import derived

# 1–2 coord, 3–4 methods, 5–6 diffusion. Review rotated.
ASSIGN = {1:'methods',2:'methods',3:'diffusion',4:'diffusion',5:'coord',6:'coord'}


def packets():
    rows = json.loads((HERE/'k2_inputs.json').read_text())
    assert sorted(d['id'] for d in rows) == list(ASSIGN)
    rng = random.Random(57002)
    outputs = {j:[] for j in ASSIGN.values()}
    mapping = {}
    for d in rows:
        i,t = d['id'],d['text']
        k1 = topics(t)
        k2,inv = derived(t,return_inventory=True)
        assert sorted(k1)==sorted(k2)
        forms = {_fold(w):w for w in k1}
        first = list(dict.fromkeys(forms[_fold(w)] for _, _, w, _ in inv if _fold(w) in forms))
        versions = dict(k1=k1[:6],k2=k2[:6],first=first[:6])
        mapping[i] = dict(size=len(k1), orders=versions)
        selected = sorted({w for v in versions.values() for w in v})
        rng.shuffle(selected)
        outputs[ASSIGN[i]].append(dict(id=i,text=t,words=selected))
    return outputs,mapping


def summarize(run):
    p, mapping = packets()
    summary = []
    for reviewer, rows in p.items():
        assert sorted(d['id'] for d in run[reviewer]) == sorted(d['id'] for d in rows)
        for row in rows:
            i = row['id']
            d = next(x for x in run[reviewer] if x['id']==i)
            words = dict(zip(row['words'], d['grades'],strict=True))
            assert set(words.values()) <= {'00','10','11'}
            versions = mapping[i]['orders']
            scores = {k:sum(words[t]=='11' for t in items) for k,items in versions.items()}
            summary.append(dict(id=i,reviewer=reviewer,n=len(words),available=mapping[i]['size'],
                                invalid=[k for k,v in words.items() if v=='00'],
                                invalid_k2=[k for k in versions['k2'] if words[k]=='00'],**scores))
    return sorted(summary,key=lambda x:x['id'])


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('folder',type=Path)
    arg.add_argument('--check',action='store_true')
    args=arg.parse_args()
    if args.check:
        run = {j:json.loads((args.folder/j/'grades.json').read_text()) for j in sorted(set(ASSIGN.values()))}
        summary = summarize(run)
        print(summary)
        save(HERE/'k2_grades.json',dict(run=run,summary=summary))
    else:
        for j, data in packets()[0].items():
            folder=args.folder/j
            folder.mkdir(parents=True,exist_ok=True)
            (folder/'RUBRIC.md').write_text(RUBRIC)
            save(folder/'items.json',data)
            print(j, [len(row['words']) for row in data])


if __name__ == '__main__':
    main()
