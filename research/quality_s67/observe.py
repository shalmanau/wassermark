"""One-step interventions on all planned S49 histories. No alternative continuation."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from research.trace_s49.audit import check_text, digest, require, verify_rows
from research.trace_s49.blind import read, ORDERS
from wassermark.lexical_pivot import Lexicon
from wassermark.pivot_sampling import Projection, pools

from .level import Box, LEVELS, distribution, edt, excess

HERE=Path(__file__).parent
S49=HERE.parent/'trace_s49'
STAGES=('paired','fastcpu','ar4')
POLICIES=('cold','original','edt','conf','reheat','box','flat','box_open','flat_open')


def lexicon():
    raw=(HERE/'words.txt').read_text()
    left,right=raw.removeprefix('en\n').split('\nru\n')
    return {'en':frozenset(left.split()),'ru':frozenset(right.split())}


def labels_for(events,prob,won,seen):
    """Labels exclude background, continuations and permanently retired cells."""
    _,mass=pools(events,prob,won)
    which={e:i+1 for i,e in enumerate(e for e in mass if e is not None and len(e[1])==1)}
    labels=np.array([which.get(e,0) for e in events],dtype=int)
    history=np.array([0.,*(seen.get(e,0.) for e in which)])
    fresh=history==0
    fresh[0]=False
    return labels,list(which),mass,history,fresh


def variants(q,r,labels,allowed,sharp):
    """Keep earlier clocks and all protected IDs fixed at their cold probability."""
    out={}
    if len(set(labels[allowed]))<2:
        return {k:q for k in ('box','flat','box_open','flat_open','reheat')}
    for name in ('box','flat'):
        b=Box.from_rows(q,r,labels,allowed,unbounded=name=='flat')
        v=q.copy()
        v[allowed]=b.lift(b.best())
        out[name+'_open']=v
        out[name]=q if sharp else v
    v=q.copy()
    if not sharp:
        v[allowed]=r[allowed]/r[allowed].sum()*q[allowed].sum()
    out['reheat']=v
    return out


def evaluate(logits,original,labels,fresh,style,history,peak,sharp):
    """All candidate actions use pre-draw data only."""
    cold=distribution(logits,.5)
    items={'cold':cold,'original':original,'edt':distribution(logits,edt(logits)),
           'conf':cold if sharp else original}
    admissible=(labels>0)&style
    allowed=admissible&fresh[labels]
    items.update(variants(cold,original,labels,allowed,sharp))
    main=allowed & (not sharp)
    outcome=Counter()
    outcome['strict_slots']=int(len(set(labels[main]))>=2)
    outcome['any_slots']=int(len(set(labels[admissible]))>=2)
    outcome['sharp']=int(sharp)
    outcome['strict_mass']=float(cold[main].sum())
    for name,v in items.items():
        require(np.all(v>=0) and abs(math.fsum(v)-1)<1e-11, 'invalid new distribution')
        diff=np.abs(v-cold)
        protected=float(diff[~main].sum())
        if name in ('reheat','box','flat'):
            require(protected==0., 'protected ID changed')
        if name=='box':
            require(np.all((v>=np.minimum(cold,original))&(v<=np.maximum(cold,original))),
                    'probability outside corridor')
        outcome[name+'_TV']=.5*float(diff.sum())
        positive=v>0
        outcome[name+'_KL']=float(v[positive] @ (np.log(v[positive])-np.log(cold[positive])))
        outcome[name+'_protected_l1']=protected
        m=np.bincount(labels,weights=v,minlength=len(fresh))
        for b,value in zip(LEVELS,excess(m[fresh]),strict=True):
            outcome[f'{name}_{b}']=float(value)
    for bound in ('box','flat'):
        low=np.zeros(len(LEVELS))
        improved=low.copy()
        if outcome['any_slots']:
            c=Box.from_rows(cold,original,labels,admissible,unbounded=bound=='flat')
            low=c.max_gain(history[c.cell_ids])
            improved=c.max_gain(history[c.cell_ids],peak[c.cell_ids])
        for b,v,w in zip(LEVELS,low,improved,strict=True):
            main_gain=outcome[f'{bound}_{b}']-outcome[f'cold_{b}']
            relax_gain=outcome[f'{bound}_open_{b}']-outcome[f'cold_{b}']
            require(-1e-10<=main_gain<=relax_gain+1e-10 and relax_gain<=w+1e-10 and w<=v+1e-10,
                    'excess bound violated')
            outcome[f'{bound}_upper_{b}']=float(v)
            outcome[f'{bound}_sharp_upper_{b}']=float(w)
    return outcome,main


def first_ids(tok,item,terms):
    """Offsets for the observed winner audit only. Policies never see the next BPE."""
    ids=item['ids']
    raw=tok.decode(ids,skip_special_tokens=False)
    matches=list(re.finditer(r'[A-Za-z]+|[А-Яа-яЁё]+',raw))
    require([m.group().lower().replace('ё','е') for m in matches]==terms, 'normalization')
    ends=list(itertools.accumulate(len(tok.id_to_token(i)) for i in ids))
    if not item['partial']:
        require((ends[-1] if ends else 0)==len(raw.encode()),'byte offsets')
    starts=defaultdict(list)
    for j,m in enumerate(matches):
        starts[bisect_right(ends,len(raw[:m.start()].encode()))].append(j)
    return starts


def one(item,records,logits,confidence,lex,project,style_map):
    words,edges=lex.edges(item['text'])
    starts=first_ids(lex.tok,item,words)
    seen=defaultdict(float)
    peak=defaultdict(float)
    won=set()
    counts=Counter(words=len(words),visible=item['tokens'],decisions=len(records))
    for step,raw,conf in zip(records,logits,confidence,strict=True):
        # Even a hidden-before-END slot must update clock exposures when eligible.
        events=project.project(step.prefix,step.options)[2] if step.ready else [None]*len(step.options)
        labels,active,mass,history,fresh=labels_for(events,step.prob,won,seen)
        if step.visible:
            counts['ready']+=int(step.ready)
            style=np.array([t in style_map for t in step.options])
            maxima=np.array([0.,*(peak[e] for e in active)])
            values,allow=evaluate(raw,step.prob,labels,fresh,style,history,maxima,conf>=.90)
            counts.update(values)
            ix=step.selected
            tag=events[ix]
            counts['style_winner']+=int(style[ix])
            counts['style_retired']+=int(style[ix] and tag in won)
            counts['style_stale']+=int(style[ix] and labels[ix]>0 and not fresh[labels[ix]])
            counts['style_inactive']+=int(style[ix] and labels[ix]==0 and tag not in won)
            counts['style_fresh_locked']+=int(style[ix] and fresh[labels[ix]] and conf>=.90)
            if allow[ix]:
                counts['style_open']+=1
                indices=starts.get(step.slot,())
                hit=[j for j in indices if j and edges[j-1].features()[0]==tag]
                require(len(hit)<=1,'ambiguous word boundary')
                word=style_map[step.token].replace('ё','е')
                counts['aligned_open']+=int(bool(hit))
                counts['complete_open']+=int(any(words[j]==word for j in hit))
                counts['continued_open']+=int(any(words[j].startswith(word) and words[j]!=word for j in indices))
        # History always advances under the recorded original policy, including tails.
        for e in active:
            seen[e]+=mass[e]
            peak[e]=max(peak[e],mass[e])
        winner=events[step.selected]
        if winner is not None:
            won.add(winner)
    require(sum(counts['style_'+k] for k in ('open','inactive','retired','stale','fresh_locked'))
            ==counts['style_winner'],'style accounting')
    return counts


def summary(rows):
    by=defaultdict(list)
    for row in rows:
        by[row['category']].append(row)
    result={}
    for cat,part in by.items():
        require(len(part)==12 and len({r['id'] for r in part})==12,"missing questions")
        totals=Counter()
        for row in part:
            totals.update(row['counts'])
        scores={}
        for b in LEVELS:
            base=totals[f'cold_{b}']
            scale=100/totals['words']
            d=totals[f'original_{b}']-base
            out={}
            for name in POLICIES:
                val=totals[f'{name}_{b}']
                out[name]=dict(excess_per100=scale*val,delta_per100=scale*(val-base),
                    ratio=(val-base)/d if d>0 else None)
                if name in ('box','flat'):
                    for bound in ('upper','sharp_upper'):
                        extra=totals[f'{name}_{bound}_{b}']
                        out[f'{name}_{bound}']=dict(delta_per100=scale*extra,ratio=extra/d if d>0 else None)
            scores[str(b)]=out
        x=scores['18']['box']
        result[cat]=dict(totals=dict(totals),scores=scores,gate=bool(x['delta_per100']>=.20
                                    and x['ratio'] is not None and x['ratio']>=.25))
    return result


def run(tokenizer):
    tok=Tokenizer.from_file(str(tokenizer))
    lex,project=Lexicon(tok),Projection(tok)
    jobs={j['id']:j for j in read(S49/'questions.jsonl')}
    style=lexicon()
    vocab={k:{} for k in style}
    for i in range(151643):
        w=tok.decode([i],skip_special_tokens=False)
        if w.startswith(' '):
            for lang,v in style.items():
                if w[1:] in v:
                    vocab[lang][i]=w[1:]
    result=[]
    for stage in STAGES:
        where=S49/'evidence'/stage
        manifest=json.loads((S49/f'audit_{stage}.json').read_bytes())['files']
        for name,expected in manifest.items():
            require(digest((where/name).read_bytes())==expected,'unexpected S49 source')
        for stem in ORDERS[stage]:
            for row in read(where/(stem+'.jsonl')):
                task=jobs[row['id']]
                lang=task['lang']
                check_text(tok,row,task)
                with np.load(where/row['file'],allow_pickle=False) as data:
                    steps=verify_rows(data,row)
                    counts=one(row,steps,data['logits'],data['confidence'],lex,project,vocab[lang])
                cat='/'.join((stage,row['model'],lang,task['style']))
                result.append(dict(category=cat,id=task['id'],counts=dict(counts)))
                print(cat,task['id'],counts['visible'],counts['strict_slots'],flush=True)
    require(len(result)==84,'wrong total')
    table=summary(result)
    gate=all(table[f'paired/{m}/en/existing']['gate'] for m in ('ar','fast'))
    return dict(rows=result,summary=table,passed=gate,
                style={lang:dict(total=len(style[lang]),single_id=len(v)) for lang,v in vocab.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tokenizer',type=Path)
    p.add_argument('--dest',type=Path,default=HERE)
    args=p.parse_args()
    out=run(args.tokenizer)
    rows=out.pop('rows')
    for fname,data in [('observed.json',out),('rows.json',rows)]:
        (args.dest/fname).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,
           sort_keys=True,indent=2 if fname=='observed.json' else None)+'\n')
    print('gate',out['passed'])
