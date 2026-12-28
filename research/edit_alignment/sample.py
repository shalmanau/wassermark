"""Small fixed pack to compare P8d and previous absolute-position generations."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.special import gammaincc
from wassermark.local_race import LocalRace
from wassermark.live_ar import LiveAR
from wassermark.projected_race import ProjectedRace, generate_ar
from wassermark.prose_token import ProseToken
from wassermark.wordcode import lexical_text


def run(models, out, scheme, threads):
    g = LiveAR(models,model='ar4',threads=threads)
    tok = ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok
    prompts = json.loads((Path(__file__).parents[1]/'prose_race/prompts.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    for i, question in enumerate(prompts[:8 if scheme=='local' else 4]):
        bit = (i+i//2)%2 if i<4 else None
        seed = (10500 if i<4 else 11500) + i
        key = 2027 if i<4 else 2039
        r = (LocalRace if scheme=='local' else ProjectedRace)(tok,np.random.default_rng([8,key]).bytes(32))
        for mode in (['detailed'] if scheme=='local' else ['original','detailed']):
            destination = out/f'{i}-{mode}.json'
            if destination.exists():
                raise FileExistsError(destination)
            text, meta = generate_ar(g,r,[dict(role='user',content=question)],seed=seed,
                           mode='marked',bit=bit,limit=482 if mode=='detailed' else 218,length=mode)
            d = r.detect(text)
            if r.detect(lexical_text(text).upper()) != d:
                raise RuntimeError('retype check failed')
            record = dict(model='ar4', question=i, key=key, scheme=scheme, text=text,
                          sha256=hashlib.sha256(text.encode()).hexdigest(), detector=d, generator=meta)
            destination.write_text(json.dumps(record,ensure_ascii=False,indent=2))
            p = d['p'] if bit is not None else (float(gammaincc(d['units'],d['s1'])) if d['count']>=8 else 1.)
            ok = p<=.01 and (bit is None or d['guess']==bit)
            print(i,mode,d['count'],p,ok,meta['seconds'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('models',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--scheme',choices=['local','absolute'],default='local')
    p.add_argument('--threads',type=int,default=1)
    run(**vars(p.parse_args()))
