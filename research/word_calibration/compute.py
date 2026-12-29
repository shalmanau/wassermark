"""One tokenization, six independent maps. No GPU or per-query calibration search."""
import argparse
import json
from pathlib import Path
import numpy as np
from wassermark.word_tracks import TrackReader,tail
from wassermark.word_track_race import TrackRace
from wassermark.wordcode import MIN_WORDS
from wassermark.prose_generate import vocabulary
from research.false_positive.prepare import digest
from .data import GROUPS,HERE

KEYS=(634807,634811,634817,634771,634781,634793)


def compute(source,tokenizer,group,mode='rim3'):
    meta=json.loads((source/"data.json").read_bytes())
    path=source/(group+".json")
    assert digest(path)==meta["groups"][group]["sha"]
    rows=json.loads(path.read_bytes())
    assert len(rows)==2*meta["half"]
    tok=vocabulary(tokenizer)
    readers=[TrackReader(TrackRace(tok,np.random.default_rng([8,seed]).bytes(32)),mode=mode) for seed in KEYS]
    out=np.ones((len(rows),len(KEYS)),dtype=np.float64)
    for i,(_,text) in enumerate(rows):
        count,points=readers[0].rows(text)
        assert count>=MIN_WORDS
        n=sum(p.size for p in points)
        for k,r in enumerate(readers):
            out[i,k]=tail(n,sum(map(r.score,points)),r.scale)
            if i%500==0:
                assert r.detect(text)==out[i,k]
        if (i+1)%1000==0:
            print(group,i+1,flush=True)
    np.save(source/(group+".npy"),out,allow_pickle=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("tokenizer",type=Path)
    p.add_argument("group",choices=GROUPS)
    compute(**vars(p.parse_args()))
