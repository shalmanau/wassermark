"""Numerical cross-check of the library-only Fast-dLLM adapter against fast_ref."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from wassermark.qwen25 import Qwen25, END, SOURCES


def diff(a,b):
    if a.shape!=b.shape:
        raise ValueError('incompatible logits')
    err=np.abs(a.astype('float64')-b.astype('float64'))
    return dict(shape=list(a.shape),max_abs=float(err.max()),mean_abs=float(err.mean()),
                top_one_match=bool((a.argmax(-1)==b.argmax(-1)).all()),
                top_one=a.argmax(-1).ravel().tolist())


@torch.inference_mode()
def run(path,reference,out):
    ref=np.load(reference,allow_pickle=False)
    dtype=str(ref['dtype'])
    model=Qwen25.load(path,dtype=getattr(torch,dtype))
    x=torch.from_numpy(ref['input'])
    cols=torch.from_numpy(ref['cols'])
    pad=torch.zeros(1,dtype=torch.long)
    whole=x.size(1)-32
    s,_=model.block_logits(x,pad,cols)
    p,cache=model.block_logits(x[:,:whole],pad,cols[:1],update=True)
    r,_=model.block_logits(x[:,whole:],pad,cols[1:]-whole,cache=cache)
    if cache.get_seq_length()!=whole:
        raise RuntimeError('cache mutated during partial reveal')
    results=dict(revision=SOURCES[path.name]['revision'],dtype=dtype,prefix=int(ref['prefix']),
                 indices=cols.tolist(),torch=torch.__version__,threads=torch.get_num_threads(),
                 direct=diff(ref['scores'],s.float().numpy()),
                 cached=diff(ref['cached'],torch.cat((p,r),1).float().numpy()))
    print(results,flush=True)
    if reference.with_suffix('.json').is_file():
        source=json.loads(reference.with_suffix('.json').read_text())
        prompt=x[:,:int(ref['prefix'])].tolist()[0]
        start=time.perf_counter()
        actual,calls=model.sample_fast([prompt],max_new_tokens=64)
        ids=source['tokens']
        results['decode']=dict(matches_reference=actual[0]==(ids[:-1] if ids[-1]==END else ids),
                               visible_tokens=len(actual[0]),calls=calls,
                               text=model.tokenizer.decode(actual[0]),seconds=time.perf_counter()-start)
    out.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
    print(results.get('decode'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('path','reference','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
