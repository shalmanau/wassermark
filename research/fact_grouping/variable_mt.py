"""Complete the MT table and evaluate the unchanged English writer (S51-C)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
from time import process_time

import numpy as np

from .live_blind import HERE, check, data, dump
from .live_paths import translate, segments
from .variable import legal_phrases, grid, perform


def admitted():
    votes, grades = check(json.loads((HERE/'live_reviews.json').read_text()))
    return {i:(len(d['facts']),legal_phrases(i,d,grades))
            for i,d in data().items() if votes[i]>=2}


def supplement(path: Path, inputs, model: Path):
    missing = list(dict.fromkeys(t for _, edges in admitted().values()
                                  for t in edges.values() if t not in inputs))
    output = translate(model, missing)
    if set(output['translations']) != set(missing):
        raise ValueError('Missing or extra translation')
    dump(path, output)
    return output


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--out',type=Path, default=HERE/'variable_transfer.json')
    arg.add_argument('--additional', type=Path, default=HERE/'variable_more.json')
    arg.add_argument('--model',type=Path, help='Use for a fresh local translation only')
    args=arg.parse_args()
    t=process_time()
    old = json.loads((HERE/'live_mt.json').read_text())
    mt = dict(old['translations'])
    if args.model:
        extra = supplement(args.additional,mt,args.model)
    else:
        extra = json.loads(args.additional.read_text())
    for k in ('model','weights','batch','max_new_tokens'):
        assert old[k]==json.loads(json.dumps(extra[k]))
    assert not set(mt) & set(extra['translations'])
    mt.update(extra['translations'])
    print('Additional',len(extra['translations']),'phrases',
          'max_tokens',extra['longest_actual'],'total',len(mt),'CPU',process_time()-t)
    mismatches = [s for s in mt.values() if segments(s)!=[s]]
    print('Different boundaries',len(mismatches))
    if mismatches:
        raise ValueError('Replay needs the separately registered public resegmentation branch')
    prev = json.loads((HERE/'variable.json').read_text())
    docs = {}
    for i,(m,edges) in admitted().items():
        public=grid(m,edges,mt)
        baseline=grid(m,edges)
        assert public.keys()==baseline.keys()
        for n in public:
            np.testing.assert_array_equal(public[n][0],baseline[n][0])
        score=perform(i,max(6,(m+1)//2),public)
        old_score=prev['docs'][str(i)]['full']
        # All choices and outcomes formerly available on English must be identical.
        canonical = json.loads(json.dumps(score))
        for a,items in canonical.items():
            for mode in ('independent','shared','fixed'):
                expected=old_score[a][mode]['runs']
                for x,y in zip(items[mode]['runs'], expected, strict=True):
                    assert {k:v for k,v in x.items() if k not in ('de','both')} == y
                print(i,a,mode,items[mode]['metrics'])
        docs[i]=score
    dump(args.out,dict(trials=prev['trials'],seeds=prev['seeds'],docs=docs))
    print('CPU',process_time()-t,'maxRSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main()
