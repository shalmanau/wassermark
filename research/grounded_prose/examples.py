"""Generate S13 on exactly the supplied balanced pairs. No token watermark here."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from research.grounded_prose.generate import digest,evaluate

DATA='79b989245d298e6a6a5f87e474caf9d5819e639b1be9a46ef3e8b27e0090c080'


def requests(path,expected=DATA):
    if digest(path)!=expected:
        raise ValueError('unexpected prompt packet')
    pairs=defaultdict(list)
    for line in path.read_text().splitlines():
        task=json.loads(line)
        if set(task)!={'arm','source','seed','prompt','system'}:
            raise ValueError('only the model inputs are allowed')
        pairs[task['source']].append(task)
    if not pairs or (expected==DATA and len(pairs)!=6):
        raise ValueError('prompt count mismatch')
    jobs=[]
    for i,group in enumerate(pairs.values()):
        if (len(group)!=2 or {r['arm'] for r in group}!={'plain','marked'}
                or group[0]['seed']!=group[1]['seed'] or group[0]['system']!=group[1]['system']):
            raise ValueError('need matched prompts with the same system and seed')
        for j in np.random.default_rng([67331,i]).permutation(2):
            # Key zero only satisfies the ordinary sampler API. It does not mark logits.
            jobs.append(dict(group[j],channel='plain',bits=0,payload=None,key=0))
    return jobs


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','models','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--expected',default=DATA)
    p.add_argument('--experiment',default='S13')
    a=p.parse_args()
    evaluate(requests(a.data,a.expected),a.models,a.out,digest_data=a.expected,limit=192,temp=.70,
             experiment=a.experiment)
