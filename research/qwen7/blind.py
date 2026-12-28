"""One fixed masked packet and the R2Q three-criterion ballot."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from research.qwen7.records import ARMS, FAMILIES, load

ORDER = [(f,a) for f in FAMILIES for a in ARMS]


def groups():
    rng = np.random.default_rng(77231)
    return [[(*ORDER[j],i) for j in rng.permutation(len(ORDER)).tolist()] for i in range(6)]


def packet(questions, records, out):
    out.mkdir(parents=True,exist_ok=True)
    for i,(q,keys) in enumerate(zip(questions,groups(),strict=True)):
        lines = [f"{i+1} {q['prompt']} / {q['answer']}", q['support']]
        for j,key in enumerate(keys,1):
            lines.append(str(j)+' '+records[key]['text'].replace('\n',' ').replace('\r',' '))
        (out/f'{i+1:02}.txt').write_text('\n'.join(lines)+'\n')


def ratings(path):
    lines = [line.split() for line in path.read_text().splitlines() if line.strip()]
    if (len(lines)!=6 or any(len(row)!=10 or any(len(a)!=3 or not set(a)<=set('012')
                                               for a in row) for row in lines)):
        raise ValueError('Expected six lines of ten R2Q three-digit grades')
    return {key:score for keys,line in zip(groups(),lines,strict=True)
            for key,score in zip(keys,line,strict=True)}


def run(tokenizer,data,folder,out):
    _, questions,records, _ = load(tokenizer,data,folder)
    packet(questions,records,out)
    print('Reconciled 60 answers, six masked packets prepared')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer','data','folder','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
