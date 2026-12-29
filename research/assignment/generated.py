"""One fixed readout for real generations, no empirical threshold fitting.

C1 reads first samples from the original four-way runs. Q2/Q3/Q7 read prepared
vectors and keep prompt-only and cross-input controls separate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from wassermark.assignment import slot_key
from wassermark.cards import CardMarker
from wassermark.evaluation import rank_auc
from wassermark.fractional import detect, mark
from research.fractional.batch import evaluate_batch as fractional_eval
from .analysis import ALPHAS, metrics, null_p
from .batch import SEEDS, SKIP, evaluate_batch
from .design import attacks
from .heldout import number

N=12
C1_SHA='83facfd82296818ef46efed7eb978a5581c40bb9bd695805b0eda939a2481dd3'
FAMILIES={'c1':('distilgpt2','mdlm'),'q2':('ar','fast'),'q7':('ar','fast'),'q3':('ar','mdlm')}
FOCUS=('W_dp','M_dp','U_linear6','R_linear6','U_step6')


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read_views(path,count,variants=1):
    with np.load(path,allow_pickle=False) as data:
        if set(data.files)!={'en','de','ru'}:
            raise ValueError('incomplete views')
        result={}
        for lang,v in data.items():
            shape=(count,N,variants,384) if variants>1 else (count,N,384)
            if v.shape!=shape or not np.allclose(np.linalg.norm(v,axis=-1),1.,atol=2.e-5):
                raise ValueError(f'bad vectors {path}/{lang}')
            result[lang]=v[:,:,0] if variants>1 else v
        return result


def all_scores(src,tgt,seed,plans,*,labels=('en','trans')):
    out={}
    for fn in (evaluate_batch,fractional_eval):
        for scenario,methods in fn(src,tgt,seed,plans,labels=labels):
            d=out.setdefault(scenario,{})
            if d.keys()&methods.keys():
                raise ValueError('duplicate scores')
            d.update(methods)
    return out


def metrics_rows(scores,base):
    for scenario,methods in scores.items():
        m=N-N//4 if scenario.endswith('_delete') else N
        for method,x in methods.items():
            if x.ndim!=2 or x.shape[1]!=2 or not np.isfinite(x).all():
                raise ValueError('bad score matrix')
            mode,p=null_p(method,x,m,N)
            auc=rank_auc(x[:,1],x[:,0])
            invalid=(x==SKIP).sum(axis=0).tolist()
            for alpha in ALPHAS:
                yield dict(**base,scenario=scenario,method=method,mode=mode,alpha=alpha,
                           m=m,lists=len(x),skip_neg=invalid[0],skip_pos=invalid[1],
                           **metrics(p<=alpha,auc))


def report(views,collection,model,tag):
    b=len(views['en'])
    plans=attacks(collection,N,b)
    for seed in SEEDS:
        base=dict(model=model,view=tag,seed=seed)
        scores=all_scores(views['en'],views['de'],seed,plans,labels=('en','de'))
        second=all_scores(views['en'],views['ru'],seed,plans,labels=('en','ru'))
        for label,methods in second.items():
            if label.startswith('en'):
                for m,values in methods.items():
                    np.testing.assert_array_equal(values,scores[label][m])
            else:
                scores[label]=methods
        yield from metrics_rows(scores,base)


def cross(questions,answers,model):
    """Distinguish source order from properties of the released answer text."""
    plans=attacks('sci',N,len(answers))
    for seed in SEEDS:
        for tag,x,y in (('q_to_a',questions,answers),('a_to_q',answers,questions)):
            d=all_scores(x,y,seed,{'none':plans['none']},labels=('en','target'))
            yield from metrics_rows({'en':d['target']},dict(model=model,view=tag,seed=seed))


def question_only(questions):
    plans=attacks('sci',N,len(questions))
    for seed in SEEDS:
        d=all_scores(questions,questions,seed,plans)
        yield from metrics_rows({k:v for k,v in d.items() if k.startswith('en')},
                                dict(model='source',view='question',seed=seed))


def time_marker(vectors,*,rounds=5):
    """CPU timing excluding embedding, reference preparation and token generation."""
    d=vectors.shape[-1]
    result={}
    for name in ('W_dp','M_dp','U_linear6','R_linear6'):
        if name.endswith('_dp'):
            marker=CardMarker.demo(slots=N,profile='iid' if name=='W_dp' else 'ma1',dim=d)
            place=marker.order
            read=marker.detect
        else:
            key=slot_key(2027,6,d)
            place=lambda x:mark(x,key,geometry=name[0])
            read=lambda x:detect(x,key,geometry=name[0])
        timer=time.process_time_ns
        # The first detection can include a simulated reference table. Warm
        # it with an admissible synthetic group even if a real input abstains.
        read(np.eye(N,d))
        measurements=[]
        for _ in range(rounds):
            for x in vectors:
                a=timer()
                order=place(x)
                b=timer()
                if order is not None and not np.array_equal(np.sort(order),np.arange(N)):
                    raise AssertionError('a source was changed')
                y=x if order is None else x[order]
                c=timer()
                read(y)
                end=timer()
                measurements.append(((b-a)/1.e6,(end-c)/1.e6))
        stats=np.asarray(measurements)
        result[name]=dict(rounds=rounds,lists=len(vectors),
            place_cpu_ms=np.quantile(stats[:,0],[.5,.95]).tolist(),
            read_cpu_ms=np.quantile(stats[:,1],[.5,.95]).tolist())
    return result


def compare_c1(old,rows,model,tag):
    """Check all common H1 counts against the generation experiment."""
    original={(x['lang'],x['seed'],x['whiten'],x['alpha']):(x['tp'],x['fp']) for x in old}
    same={}
    for row in rows:
        if row['model']!=model or row['view']!=tag or row['scenario'] not in ('en','de','ru'):
            continue
        if row['method'] not in ('white_rank','raw_rank'):
            continue
        key=(row['scenario'],row['seed'],row['method']=='white_rank',row['alpha'])
        same[key]=(row['tp'],row['fp'])
    if len(original)!=36 or same!=original:
        wrong=[(k,v,same.get(k)) for k,v in original.items() if same.get(k)!=v]
        raise AssertionError(f'check H1 overlap: {wrong[:5]}')
    return len(same)


def c1_sources(prompts,raw):
    if sha(prompts)!=C1_SHA:
        raise ValueError('C1 prompt checksum mismatch')
    ids=[json.loads(line)['id'] for line in prompts.read_text().splitlines()[:120]]
    if len(set(ids))!=120:
        raise ValueError('C1 duplicate IDs')
    expected=[(k,j) for k in ids for j in range(4)]
    prefixes=None
    for name in FAMILIES['c1']:
        rows=[json.loads(line) for line in (raw/f'{name}.jsonl').read_text().splitlines()]
        if [(r['id'],r['variant']) for r in rows]!=expected:
            raise ValueError('C1 prompt or draw order mismatch')
        if any(len(r['prompt_ids'])!=16 or len(r['completion_ids'])!=32 for r in rows):
            raise ValueError('C1 generation length mismatch')
        p=[r['prompt_ids'] for r in rows]
        if prefixes is not None and prefixes!=p:
            raise ValueError('models used different prompts')
        prefixes=p
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def nonempty_count(info,experiment):
    """Q2 and Q7 store fractions, Q3 stores a count. Reject inconsistent metadata."""
    n=info['n']
    raw=info['nonempty']*n if experiment in ('q2','q7') else info['nonempty']
    if not 0<=raw<=n or abs(raw-round(raw))>1.e-7:
        raise ValueError('bad nonempty count')
    return int(round(raw))


def decisions(rows,experiment,model,nonempty):
    thresholds=(9,4) if experiment=='c1' else (0,16)
    result={}
    for method in FOCUS:
        subset={r['scenario']:r for r in rows if r['model']==model and r['view']=='completion' and
                r['method']==method and r['alpha']==.01 and r['seed']==2027}
        entry={s:[d['tp'],d['fp'],d['skip_pos']] for s,d in subset.items()}
        ok=entry['en'][0]>=thresholds[0] and entry['de'][0]>=thresholds[1]
        if experiment!='c1':
            count=subset['en']['lists']
            ok=ok and nonempty>=.9*count*N and entry['en'][2]<=.2*count
        result[method]=dict(signal_pass=bool(ok),deletion_goal=entry['de_delete'][0]>=10
                            if experiment!='c1' else None,tp_fp_skip=entry)
    return result


def write_report(dest,rows,extra):
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:number(v) for k,v in row.items()})
    (dest/'summary.json').write_text(json.dumps(extra,indent=2,allow_nan=False)+'\n')


def run(experiment,raw,prompts,out):
    info=dict(experiment=experiment,timing={},counts={},inputs={},paired_order_checks=0)
    if experiment=='c1':
        info['source_digest']=c1_sources(prompts,raw)
        info['runtime']=json.loads((raw/'cards.json').read_text())
        old=info['runtime'].pop('order')
        variants,groups,collection=4,10,'cgt'
    else:
        meta=json.loads((raw/'views.json').read_text())
        if meta['experiment']!=experiment or sha(prompts)!=meta['pilot_sha256']:
            raise ValueError('wrong Qwen source')
        info['runtime']=meta
        variants,groups,collection=1,32,'sci'
        questions=np.load(raw/'questions.npy',allow_pickle=False)
        if questions.shape!=(groups,N,384) or sha(raw/'questions.npy')!=meta['outputs']['questions.npy']:
            raise ValueError('wrong prompt vectors')
    rows=[]
    for model in FAMILIES[experiment]:
        for tag in ('completion','text'):
            name=f'{model}-{tag}'
            file=raw/f'{name}.npz'
            v=read_views(file,groups,variants=variants)
            info['inputs'][file.name]=sha(file)
            if experiment!='c1' and sha(file)!=meta['outputs'][file.name]:
                raise ValueError('bad view checksum')
            rows.extend(report(v,collection,model,tag))
            info['timing'][name]=time_marker(v['en'])
            if experiment=='c1':
                info['paired_order_checks']+=compare_c1(old[name],rows,model,tag)
            elif tag=='completion':
                rows.extend(cross(questions,v['en'],model))
        nonempty=0 if experiment=='c1' else nonempty_count(meta['generation']['families'][model],experiment)
        info['counts'][model]=decisions(rows,experiment,model,nonempty)
    if experiment!='c1':
        rows.extend(question_only(questions))
    write_report(out,rows,info)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment',choices=FAMILIES)
    for arg in ('raw','prompts','out'):
        p.add_argument(arg,type=Path)
    run(**vars(p.parse_args()))
