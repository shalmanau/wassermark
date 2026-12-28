"""Streaming calibration experiment. All texts stay outside the repository."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from wassermark.prose_token import ProseToken
from wassermark.projected_race import ProjectedRace
from wassermark.local_race import LocalRace
from wassermark.joint import JointReader, Evidence, combine
from wassermark.robust_words import RobustWords, SIZE
from wassermark.wordcode import WordCode, ALPHA, MODULUS


def construct(tok,key):
    rng=np.random.default_rng([6601,key])
    editor=RobustWords(rng.bytes(32),int(rng.integers(SIZE)))
    old=WordCode(rng.bytes(32),int(rng.integers(MODULUS)))
    return JointReader(editor,ProjectedRace(tok,rng.bytes(32)),ProjectedRace(tok,rng.bytes(32)),
                       LocalRace(tok,rng.bytes(32)),LocalRace(tok,rng.bytes(32)),old)


def profiles(items):
    primary=combine(items)
    archive=combine(items,legacy=True)
    no_scan=combine(items,positional_scan=False)
    p8=min(items['abs'],items['abs_bit'],key=lambda x:x.p)
    old=items['legacy'] if items['legacy'].p <= ALPHA else Evidence(min(1.,ALPHA+2*p8.p),p8.number,p8.rule)
    uncorrected=min((items[k] for k in ('editor','local','local_bit','scan','scan_bit')),key=lambda x:x.p)
    return dict(primary=primary,archive=archive,no_scan=no_scan,old=old,uncorrected=uncorrected,**items)


def run(models,source,output,key):
    config=json.loads(Path(__file__).with_name('data.json').read_text())
    with source.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==config['data_sha256']
    tok=ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok
    r=construct(tok,key)
    with source.open() as f,output.open('x') as out:
        for i,line in enumerate(f):
            row=json.loads(line)
            for name in config['groups']:
                t=time.process_time()
                values,count,units=r.assess(row[name],controls=True)
                scores=profiles(values)
                seconds=time.process_time()-t
                result={k:[a.p,a.number,a.rule] for k,a in scores.items()}
                out.write(json.dumps(dict(idx=i,group=name,count=count,n=units,ms=round(1000*seconds,4),results=result),
                        allow_nan=False,separators=(',',':'))+'\n')
            if i%250==0 or i+1==config['n']:
                print(key,i+1,flush=True)
                out.flush()
    assert i+1==config['n']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['models','source','output']:
        p.add_argument(name,type=Path)
    p.add_argument('key',type=int,choices=[3011,3037,3061])
    run(**vars(p.parse_args()))
