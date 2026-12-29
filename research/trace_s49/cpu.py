"""S49-C. Unmarked conditional paths on the local, pinned llama.cpp stack."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
from scipy.special import logsumexp

from wassermark.live_ar import LiveAR, SOURCES, prompt
from wassermark.projected_race import distribution, weighted_choice
from .audit import check_text, digest, tokenizer, verify_rows, opportunities, ProjectedRace, QwenProjector
from .blind import HERE, read
from .steps import PAD, START, END, LIMIT, TOP, TEMP


def prep(logits, recent, penalty=1.07):
    raw = logits.astype(float)
    rep = np.unique(np.asarray(recent[-64:],dtype=int))
    raw[rep] = np.where(raw[rep]>0,raw[rep]/penalty,raw[rep]*penalty)
    raw[START] = -np.inf
    raw = raw[:END+1]
    sel = np.argpartition(-raw,TOP-1)[:TOP]
    ids = sel[np.lexsort((sel,-raw[sel]))]
    vals = raw[ids].astype(np.float32)
    conf = np.exp(vals.astype(float) - logsumexp(raw.astype(np.float32).astype(float)))
    w = np.exp((vals.astype(float)-float(vals[0]))/TEMP)
    p = w/w.sum()
    return ids, vals, p, conf.sum(), conf[0]


def draw(llm, tok, job, out):
    msg = [dict(role='user',content=job['prompt'])]
    text = prompt(msg,False,instruct=True,length='detailed')
    initial = llm.tokenize(text.encode(),special=True)
    if initial!=tok.encode(text,add_special_tokens=False).ids or job['system'] not in text:
        raise ValueError('incompatible chat input')
    seed = job['seed']
    rng = np.random.default_rng(seed)
    reference = np.random.default_rng(seed)
    tokens, trace = [], []
    elapsed, start = 0., time.perf_counter()
    changed, diffs = 0, 0
    llm.reset()
    llm.eval(initial)
    for i in range(LIMIT['ar4']):
        if i:
            llm.eval(tokens[-1:])
        t0 = time.perf_counter()
        logits = np.ctypeslib.as_array(llm._ctx.get_logits(),shape=(llm.n_vocab(),))
        history = (initial+tokens)[-64:]
        live, base = distribution(logits,history,TEMP,TOP)
        ids, vals, p, mass, confidence = prep(logits,history)
        changed += int(not np.array_equal(live,ids))
        j = min(TOP-1,int(np.searchsorted(np.cumsum(p),rng.random(),side='right')))
        token = int(ids[j])
        diffs += int(token!=live[weighted_choice(base,reference)])
        trace.append((i,i+1,True,token,mass,confidence,ids,vals))
        elapsed += time.perf_counter()-t0
        if token>=PAD:
            break
        tokens.append(token)
    seconds = time.perf_counter()-start
    fields = ('slot','forward','open','chosen','top_mass','confidence','ids','logits')
    types = (np.int32, np.int32, np.bool_, np.int32, np.float32, np.float32, np.int32, np.float32)
    data = {k:np.asarray(v,dtype=d) for k,v,d in zip(fields,zip(*trace),types,strict=True)}
    answer = tok.decode(tokens,skip_special_tokens=False).strip()
    if answer!=llm.detokenize(tokens).decode('utf-8','replace').strip():
        raise ValueError('GGUF and reference decoding disagree')
    record = dict(model='ar4',id=job['id'],file='ar4-'+job['id']+'.npz',seed=seed,
                  prompt_tokens=len(initial),tokens=len(tokens),forwards=len(trace),decisions=len(trace),
                  capped=len(tokens)==LIMIT['ar4'],ids=tokens,text=answer.rstrip('\ufffd'),
                  partial=answer.endswith('\ufffd'),changed_top=changed,different_token=diffs,
                  seconds=seconds,diagnostic_seconds=elapsed)
    check_text(tok,record,job)
    verify_rows(data,record)
    np.savez_compressed(out/record['file'],**data)
    return record


def jobs():
    return [r for r in read(HERE/'questions.jsonl') if r['lang']=='ru' and r['style']=='existing']


def save(path,data):
    staging = path.with_suffix('.partial')
    staging.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n')
    staging.replace(path)


def run(models, out):
    import llama_cpp
    if llama_cpp.__version__!='0.3.38':
        raise ValueError('use the pinned chat environment')
    out.mkdir(exist_ok=False,parents=True)
    tok = tokenizer(models,'ar4')
    t0 = time.perf_counter()
    model = LiveAR(models,model='ar4',threads=1)
    meta = dict(experiment='S49-C',model=SOURCES['ar4'][2],sha256=SOURCES['ar4'][3],
                workload=digest((HERE/'questions.jsonl').read_bytes()), load_s=time.perf_counter()-t0,
                threads=1,python=platform.python_version(),llama_cpp=llama_cpp.__version__,numpy=np.__version__,
                limit=LIMIT['ar4'],top=TOP,temperature=TEMP,penalty=1.07)
    with (out/'answers.jsonl').open('x') as stream:
        for i,j in enumerate(jobs(),1):
            row = draw(model.llm,tok,j,out)
            print(json.dumps(row,ensure_ascii=False),file=stream,flush=True)
            print(i, j['id'],row['tokens'],round(row['seconds'],2),row['changed_top'],row['different_token'],flush=True)
            meta.update(n=i,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            save(out/'run.json',meta)


def audit(models,out):
    summary = {}
    tok = tokenizer(models,'ar4')
    project = QwenProjector(ProjectedRace(tok,bytes(32)))
    for job,row in zip(jobs(),read(out/'answers.jsonl'),strict=True):
        check_text(tok,row,job)
        with np.load(out/row['file'],allow_pickle=False) as data:
            steps = verify_rows(data,row)
        summary[row['id']] = opportunities(project,row,steps)
    files = {f.name:digest(f.read_bytes()) for f in out.iterdir() if f.suffix in ('.npz','.json','.jsonl')}
    save(HERE/'audit_cpu.json', dict(rows=summary,files=files))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('models',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--check',action='store_true')
    arg = cli.parse_args()
    if not arg.check:
        run(arg.models,arg.out)
    audit(arg.models,arg.out)
