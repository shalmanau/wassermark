"""One fixed key, paired prompts, no reuse of service data or service keys."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from wassermark.projected_race import ProjectedRace, generate_ar
from wassermark.live_ar import LiveAR
from wassermark.live_mark import MarkError
from wassermark.prose_token import ProseToken
from wassermark.wordcode import lexical_text


def run(models, out, model, smoke, key, threads):
    g = LiveAR(models,model=model,threads=threads)
    tokenizer = ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok
    r = ProjectedRace(tokenizer,np.random.default_rng([8,key]).bytes(32))
    prompts = ['Почему мы видим тени?', 'What is a rainbow?'] if smoke else json.loads(
        Path(__file__).with_name('prompts.json').read_text())
    out.mkdir(parents=True,exist_ok=True)
    for i,question in enumerate(prompts):
        for mode in (['marked'] if smoke else ['plain','raw','marked']):
            name = out/f'{model}-{key}-{i:02d}-{mode}.json'
            if name.exists():
                raise FileExistsError(name)
            bit = (i+i//2)%2
            try:
                text,meta = generate_ar(g,r,[dict(role='user',content=question)],seed=10500+i,
                                        mode=mode,bit=bit)
            except MarkError as err:
                failure = dict(model=model, key=key, question=i, failure=str(err),
                               generator=dict(mode=mode, seed=10500+i, bit=bit))
                name.write_text(json.dumps(failure, ensure_ascii=False))
                print(name.name, 'failed', str(err), flush=True)
                continue
            detector = r.detect(text)
            typed = lexical_text(text).upper().replace(' ','   ')
            if r.detect(typed)!=detector:
                raise ValueError('Retyping failed')
            row = dict(model=model, key=key, question=i, sha256=hashlib.sha256(text.encode()).hexdigest(),
                       generator=meta, detector=detector, text=text)
            name.write_text(json.dumps(row,ensure_ascii=False,indent=2))
            print(name.name,meta['tokens'],meta['races'],meta['matching'],
                  'p',round(detector['p'],6),detector['guess']==bit,'seconds',
                  round(meta['seconds'],2),'sampler',round(meta['sampler'],3),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('models',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--model',choices=['ar','ar4'],default='ar')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--key',type=int,default=2027)
    run(**vars(p.parse_args()))
