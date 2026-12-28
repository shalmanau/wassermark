"""One private two-T4 paired probe. Predeclared tasks, no output resampling."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
import torch
import transformers

from research.clock_race import paired as clocks
from research.qwen7.split import MODELS, cache_check, load, statistics
from research.walsh_clock import r2s
from wassermark.clock_race import Classes
from wassermark.qwen25 import chat_text
from wassermark.walsh_local import LocalClasses, WalshLocal
from wassermark.wordcode import lexical_text

ARMS=('plain','local','local8','local16','clockmark')
KEYS=(3461,3467,3469)
DATA='c37bb7d3acd0c925292dce5793923b102e89ca09bb2422a8355ee28eec01ed45'
SYSTEM=('Explain the given correct answer to a student in one connected paragraph of about 140 to 170 words. '
        'State the answer directly, then explain two relevant reasons or steps in plain English. '
        'Use only facts in the notes that help answer the question. Do not add examples or claims outside them. '
        'Use your own wording. Do not mention the notes, repeat yourself, use a title or a list. '
        'Finish the paragraph with a complete sentence.')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request(i,row,arm):
    if arm not in ARMS:
        raise ValueError('unknown channel')
    prompt=('Question: '+row['prompt']+'\nCorrect answer: '+row['answer']+'\nNotes: '+row['support'])
    bits={'local8':8,'local16':16}.get(arm,0)
    value=int(np.random.default_rng([67217,bits,i]).integers(1<<bits)) if bits else None
    return dict(source=row['source'],prompt=prompt,system=SYSTEM,arm=arm,channel=arm,
                key=KEYS[i%3],seed=67200+i,bits=bits,payload=value)


def requests(data):
    if digest(data)!=DATA:
        raise ValueError('different R3 data')
    rows=[json.loads(s) for s in data.read_text().splitlines()]
    if len(rows)!=6 or len({r['source'] for r in rows})!=6:
        raise ValueError('different sample')
    return [request(i,r,a) for i,r in enumerate(rows)
            for a in np.random.default_rng([67219,i]).permutation(ARMS).tolist()]


def initial(tok,r):
    return tok.encode(chat_text(r['prompt'],r['system']),add_special_tokens=False).ids


def sampler(r,tok,classes):
    ch,seed,key=r['channel'],r['seed'],r['key']
    if ch in ('plain','local'):
        return r2s.base.Sampler(r2s.base.reader(tok,ch,key),ch,seed)
    if ch=='clockmark':
        return clocks.Trial(ch,seed,(classes['clock'],r2s.secret(key)),None)
    if ch in ('local8','local16') and r['bits']==int(ch[5:]):
        field=WalshLocal(classes['local'],r2s.secret(key),bits=r['bits'],message=r['payload'])
        return r2s.Trial(field,seed)
    raise ValueError('unknown channel or wrong width')


class Temperature:
    """Apply the same inverse temperature before each of the fixed R2 samplers."""
    def __init__(self,trial,temp):
        if not 0<temp<=2 or r2s.base.TEMP!=clocks.TEMP:
            raise ValueError('mismatched sampling temperatures')
        self.scale=r2s.base.TEMP/temp
        self.trial=trial
        self.forward_done=trial.forward_done
        self.seconds=0.

    def draw(self,scores,position,prefix):
        start=time.perf_counter()
        token=self.trial.draw(scores.float()*self.scale,position,prefix)
        self.seconds+=time.perf_counter()-start
        return token


def sample(net,r,prompt,classes,limit,temp):
    ch=r['channel']
    trial=sampler(r,net.tokenizer,classes)
    policy=Temperature(trial,temp)
    r2s.base.sync(net.device)
    start=time.perf_counter()
    generate=r2s.base.ar if net.family=='ar' else r2s.base.fast
    ids=generate(net,prompt,policy,limit)
    r2s.base.sync(net.device)
    elapsed=time.perf_counter()-start
    text=net.tokenizer.decode(ids).strip()
    if '\ufffd' in text and len(ids)<limit:
        raise ValueError('invalid characters')
    display=text.rstrip('\ufffd')
    retyped=lexical_text(display).upper().replace(' ','   ')
    obs=classes['local'].histogram(display)
    if obs!=classes['local'].histogram(retyped):
        raise ValueError('inconsistent lexical projection')
    if r['bits']:
        counts=trial.writer.counts
        raced,aligned=counts.total(),(counts&obs).total()
    elif ch=='clockmark':
        raced,aligned=trial.pair.sampler.counts.total(),None
    else:
        raced=len(trial.raced)
        aligned=trial.reader.matches(trial.reader.ids(display),trial.raced)
    meta={k:v for k,v in r.items() if k not in ('prompt','system')}
    return dict(meta,model=net.family,prompt_tokens=len(prompt),ids=ids,tokens=len(ids),
                capped=len(ids)==limit,text=display,incomplete_utf8=display!=text,
                seconds=elapsed,sampler=policy.seconds,forwards=trial.forwards,decisions=trial.decisions,
                entropy=trial.entropy/max(trial.decisions,1),raced=raced,aligned=aligned,
                off_prefix=getattr(trial,'off_prefix',getattr(trial,'unavailable',None)))


def save(path,data):
    staging=path.with_suffix('.partial')
    staging.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    staging.replace(path)


def one_model(family,jobs,models,out,devices,meta,start):
    for d in devices:
        torch.cuda.reset_peak_memory_stats(d)
    net,bridge,details=load(models,family,devices)
    meta['models'][family]=details
    save(out/'run.json',meta)
    tok=net.tokenizer
    prompts=[initial(tok,r) for r in jobs]
    limit,temp=meta['limit'],meta['temp']
    details['widths']=[r2s.prompt_width(x,limit,net.model.config.max_position_embeddings) for x in prompts]
    warm=dict(r2s.base.WARMUP,answer='Heat.')
    probe=initial(tok,request(0,warm,'plain'))
    details['cache']=cache_check(net,probe[:64],devices)
    classes={'clock':Classes(tok),'local':LocalClasses(tok)}
    pre=time.perf_counter()
    for arm in dict.fromkeys(r['channel'] for r in jobs):
        q=request(0,warm,arm)
        q['seed']=40001
        sample(net,q,probe,classes,8,temp)
    details['warm_s']=time.perf_counter()-pre
    for d in devices:
        torch.cuda.reset_peak_memory_stats(d)
    before=bridge.calls
    n_calls=0
    with (out/(family+'.jsonl')).open('x') as stream:
        for i,(job,prompt) in enumerate(zip(jobs,prompts,strict=True),1):
            record=sample(net,job,prompt,classes,limit,temp)
            n_calls+=record['forwards']
            if bridge.calls!=before+n_calls:
                raise RuntimeError('wrong number of forward calls')
            stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
            stream.flush()
            details.update(n=i,devices=statistics(devices),forwards=n_calls,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            meta['elapsed_s']=time.perf_counter()-start
            save(out/'run.json',meta)
            print(family,i,'of',len(jobs),round(meta['elapsed_s'],1),flush=True)


def evaluate(jobs,models,out,*,digest_data,limit,temp,experiment):
    if transformers.__version__!='4.57.6' or torch.cuda.device_count()<2:
        raise RuntimeError('requires two GPUs with Transformers 4.57.6')
    if not jobs or len({(j['source'],j['arm']) for j in jobs})!=len(jobs):
        raise ValueError('empty task or duplicate job')
    start=time.perf_counter()
    out.mkdir(exist_ok=True,parents=True)
    devices=[torch.device('cuda:0'),torch.device('cuda:1')]
    meta=dict(experiment=experiment,data=digest_data,counts=Counter(r['arm'] for r in jobs),
              python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,
              numpy=np.__version__,temp=temp,top=r2s.base.TOP,threshold=r2s.base.THRESHOLD,
              subblock=r2s.base.SUBBLOCK,limit=limit,dtype='float16',initial=statistics(devices),models={})
    save(out/'run.json',meta)
    torch.manual_seed(67200)
    for family in MODELS:
        one_model(family,jobs,models,out,devices,meta,start)
        gc.collect()
        for d in devices:
            torch.cuda.synchronize(d)
            with torch.cuda.device(d):
                torch.cuda.empty_cache()
        cleared=statistics(devices)
        meta['models'][family]['cleared']=cleared
        save(out/'run.json',meta)
        if max(x['allocated'] for x in cleared)>2**30:
            raise RuntimeError('large live tensors')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','models','out'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    evaluate(requests(a.data),a.models,a.out,digest_data=DATA,limit=384,temp=.75,experiment='R3')
