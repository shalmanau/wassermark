"""Private, restartable answer -> translations -> fixed MiniLM views for Q2/Q3/Q7.

Saves aggregate statistics, input checksums and timings in views.json. Process
the identical item IDs from the preregistered pilot, with no answer filtering.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np

from wassermark.encoders import OPUS_DE,OPUS_RU,Translator
from wassermark.minilm import MiniLM,fetch_model
from research.assignment.generated import FAMILIES,nonempty_count
from research.qwen.prepare import normalize

HERE=Path(__file__).parent
BATCH=24
LANGS={'de':OPUS_DE,'ru':OPUS_RU}


def sha(file):
    digest=hashlib.sha256()
    with file.open('rb') as fp:
        for chunk in iter(lambda:fp.read(2**20),b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(file):
    return [json.loads(row) for row in file.read_text().splitlines()]


def check(rows,prompts):
    if len(rows)!=len(prompts) or len(set(r['source'] for r in rows))!=len(prompts):
        raise ValueError('repeated or missing source')
    for r,p in zip(rows,prompts,strict=True):
        if any(r[k]!=p[k] for k in ('source','prompt','answer')):
            raise ValueError('question order or text changed')
        if not isinstance(r['completion'],str):
            raise ValueError('no generated string')


def load(experiment,raw,source):
    ref=json.loads((HERE/'sources.json').read_text())['files']['pilot']['sha256']
    if sha(source)!=ref:
        raise ValueError('unexpected question file')
    prompts=read_rows(source)
    if len(prompts)!=384:
        raise ValueError('unexpected pilot size')
    metadata=json.loads((raw/'stats.json').read_text())
    if set(metadata['families'])!=set(FAMILIES[experiment]):
        raise ValueError('wrong set of generators')
    answers={}
    files={}
    for model in FAMILIES[experiment]:
        file=raw/f'{model}.jsonl'
        rows=read_rows(file)
        check(rows,prompts)
        info=metadata['families'][model]
        digest=sha(file)
        if info['n']!=len(prompts) or digest!=info.get('sample_sha256',digest):
            raise ValueError('length or content differs from saved generation')
        count=sum(bool(normalize(row['completion'])) for row in rows)
        if count!=nonempty_count(info,experiment):
            raise ValueError('unexpected nonempty count')
        files[file.name]=digest
        answers[model+'-completion']=[row['completion'] for row in rows]
        answers[model+'-text']=[row['prompt']+' '+row['completion'] for row in rows]
    return [p['prompt'] for p in prompts],answers,dict(pilot_sha256=ref,inputs=files,generation=metadata)


def put_json(file,obj):
    tmp=file.with_suffix('.partial.json')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(file)


def translate(data,temp,tag,translator):
    texts=list(dict.fromkeys(t for items in data.values() for t in items))
    cache={}
    start=time.perf_counter()
    seconds=0.
    # Stable input order and chunk size make model padding deterministic on resume.
    for i in range(0,len(texts),BATCH*8):
        batch=texts[i:i+BATCH*8]
        path=temp/f'{tag}-{i:04d}.json'
        if path.exists():
            old=json.loads(path.read_text())
            if old['input']!=batch:
                raise ValueError('stale translation cache')
        else:
            t=time.perf_counter()
            targets=translator.translate(batch,batch_size=BATCH,beams=1,max_new_tokens=96)
            old=dict(input=batch,result=targets,seconds=time.perf_counter()-t)
            put_json(path,old)
        seconds+=old['seconds']
        cache.update(zip(batch,old['result'],strict=True))
        print(tag,len(cache),'/',len(texts),round(time.perf_counter()-start,1),flush=True)
    stats=dict(seconds=seconds,unique=len(cache),rows=sum(map(len,data.values())),
               empty=sum(not s.strip() for s in cache.values()))
    return {name:[cache[t] for t in items] for name,items in data.items()},stats


def text_digest(texts):
    return hashlib.sha256(json.dumps(texts,ensure_ascii=False).encode()).hexdigest()


def embed(texts,temp,encoder):
    unique=list(dict.fromkeys(texts))
    positions={v:i for i,v in enumerate(unique)}
    parts=[]
    seconds=0.
    for i in range(0,len(unique),192):
        group=unique[i:i+192]
        signature=text_digest(group)
        path=temp/f'embed-{i:05d}.npz'
        if not path.is_file():
            start=time.perf_counter()
            a=np.stack([encoder.encode(row) for row in group])
            t=time.perf_counter()-start
            tmp=path.with_suffix('.partial.npz')
            np.savez(tmp,values=a,signature=signature,seconds=t)
            tmp.replace(path)
        with np.load(path,allow_pickle=False) as stored:
            if stored['signature'].item()!=signature:
                raise ValueError('embedding cache signature mismatch')
            seconds+=float(stored['seconds'].item())
            parts.append(stored['values'])
    a=np.concatenate(parts)
    if a.shape!=(len(unique),384) or not np.allclose(np.linalg.norm(a,axis=1),1.,atol=2.e-5):
        raise ValueError('non-unit embedding')
    return a[[positions[v] for v in texts]],dict(seconds=seconds,unique=len(unique),rows=len(texts))


def run(experiment,raw,source,models,out):
    import torch
    from experiments.cards import fetch
    questions,answers,meta=load(experiment,raw,source)
    out.mkdir(parents=True,exist_ok=True)
    temp=out/'intermediate'
    temp.mkdir(exist_ok=True)
    packages={p:version(p) for p in ('transformers','numpy','sentencepiece','onnxruntime','tokenizers','sacremoses')}
    if packages['sacremoses']!='0.1.1':
        raise ValueError('use the recorded tokenizer library')
    workload=dict(experiment=experiment,batch=BATCH,packages=packages,torch=str(torch.__version__),
                  threads=torch.get_num_threads(),input=meta['inputs'],source=meta['pilot_sha256'])
    state=temp/'state.json'
    if state.exists() and json.loads(state.read_text())!=workload:
        raise ValueError('changed experiment signature')
    put_json(state,workload)
    meta.update(experiment=experiment,environment=workload,mt={},outputs={})
    sets={'en':answers}
    hashes=json.loads((HERE/'mt_sources.json').read_text())
    for tag in LANGS:
        model=fetch('en-'+tag,models)
        for file,expected in hashes['en-'+tag].items():
            if sha(model/file)!=expected:
                raise ValueError(f'wrong model file {file}')
        translator=Translator(model)
        translator.translate(['A warmup sentence.'],batch_size=1)
        sets[tag],meta['mt'][tag]=translate(answers,temp,tag,translator)
        meta['mt'][tag]['model']=LANGS[tag]
        del translator
        gc.collect()
    path=models/'minilm'
    fetch_model(path)
    encoder=MiniLM(path)
    encoder.encode('A warmup sentence.')
    texts=list(questions)
    for name in answers:
        for tag in sets:
            texts.extend(sets[tag][name])
    features,meta['embedding']=embed(texts,temp,encoder)
    length=len(questions)
    z=features.reshape(-1,length//12,12,384)
    np.save(out/'questions.npy',z[0],allow_pickle=False)
    meta['outputs']['questions.npy']=sha(out/'questions.npy')
    i=1
    for name in answers:
        values={}
        for tag in sets:
            values[tag]=z[i]
            i+=1
        file=out/(name+'.npz')
        np.savez(file,**values)
        meta['outputs'][file.name]=sha(file)
    if i!=len(z):
        raise AssertionError('unassigned views')
    put_json(out/'views.json',meta)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment',choices=('q2','q3','q7'))
    for arg in ('raw','source','models','out'):
        p.add_argument(arg,type=Path)
    run(**vars(p.parse_args()))
