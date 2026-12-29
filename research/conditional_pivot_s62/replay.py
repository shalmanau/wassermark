"""S62 counterfactual power calculation on recorded unmarked S49 decisions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from research.trace_s49.audit import check_text,verify_rows
from research.trace_s49.blind import read
from research.pivot_overlap.replay import Filtered
from research.word_pivots.replay import Posterior,all_edges,label,REPEATS,STAGES
from research.word_pivots.batch import ALPHAS,RULES,required
from wassermark.lexical_pivot import Lexicon
from wassermark.pivot_sampling import Projection
from wassermark.prose_generate import vocabulary
from .data import get_profile
from .factor import Field,Conditional
from .control import HERE

S49=HERE.parent/'trace_s49'
S50=HERE.parent/'word_pivots'
S53=HERE.parent/'pivot_overlap'
METHODS=('H','mask','conditional')


def apply(envelope,levels,n):
    out=np.ones((len(levels),len(RULES),n),dtype=bool)
    for i,alpha in enumerate(levels):
        if alpha<=0:
            out[i]=False
            continue
        for j,k in enumerate(RULES[:-1]):
            for size,v in envelope[k].items():
                out[i,j]&=v>=required(size,alpha)
        out[i,-1]=out[i,:-1].all(0)
    return out


def draw(item,records,project,lex,stage,profile,repeats):
    terms,edges=lex.edges(item["text"])
    old={e for edge in all_edges(edges) for e in edge.features()}
    extended=old|{(w,(h,)) for w,h in profile.labels}
    post=Posterior(extended)
    for i,s in enumerate(records):
        if s.ready:
            events=project.project(s.prefix,s.options)[2]
            post.visit(i,events,s.prob,s.selected)
    ident=stage+"/"+item["model"]+"/"+item["id"]
    seed=int.from_bytes(hashlib.sha256(ident.encode()).digest()[:8],"big")
    rng=np.random.default_rng([501007,seed])
    times=rng.exponential(size=(len(records),repeats))
    # Preserve the S50 common random numbers, then append newly queried features.
    noise={e:rng.exponential(size=repeats) for e in sorted(old)}
    noise.update({e:rng.exponential(size=repeats) for e in sorted(extended-old)})
    lookup=post.simulate(times,noise,reuse=True)
    return terms,edges,lookup


def replay(item,records,project,lex,stage,profile,thresholds,repeats=REPEATS):
    terms,edges,lookup=draw(item,records,project,lex,stage,profile,repeats)
    raw=[lookup[w,(h,)] for w,h in profile.labels]
    c=Conditional(Field(profile,raw),lookup.__getitem__)
    envelope=c.evaluate(terms,[e.group for e in edges])
    result={}
    for branch in METHODS:
        levels=[*ALPHAS,*(v[str(a)] for v in thresholds[branch].values() for a in ALPHAS)]
        if branch=='conditional':
            passed=apply(envelope,levels,repeats)
            n=len(set(e.group for e in edges))
        else:
            mask=set(profile.labels) if branch=='mask' else set()
            v=Filtered(terms,edges,lookup.__getitem__,mask)
            passed=v.report(levels,repeats)
            n=v.n
        adjusted={key:label(passed[2*i:2*i+2]) for i,key in enumerate(thresholds[branch],1)}
        result[branch]=dict(n=n,raw=label(passed[:2]),adjusted=adjusted)
    return dict(words=len(terms),model=item["model"],id=item["id"],values=result)


def summary(rows,repeats,methods=METHODS):
    total={}
    groups=sorted({(v['model'],v['id'][:2],v["id"].split("-")[-1]) for v in rows})
    for model,lang,style in groups:
        seq=[r for r in rows if r['model']==model and r['id'].startswith(lang) and r['id'].endswith(style)]
        if len(seq)!=12:
            raise ValueError("all twelve questions required")
        frame={"questions":len(seq)}
        for branch in methods:
            q=[r["values"][branch] for r in seq]
            stats={"n":sum(r["n"] for r in q)}
            for a in map(str,ALPHAS):
                raw={k:sum(r["raw"][a][k] for r in q)/(len(q)*repeats) for k in RULES}
                adj={k:float(np.mean([v[a][k] for r in q for v in r["adjusted"].values()])/repeats)
                     for k in RULES}
                stats[a]=dict(raw=raw,adjusted=adj)
            frame[branch]=stats
        total["-".join((model,lang,style))]=frame
    return total


def run(stage,folder,tok):
    root=S49/"evidence"/stage
    questions={r["id"]:r for r in read(S49/"questions.jsonl")}
    manifest=json.loads((S49/("audit_"+stage+".json")).read_text())["files"]
    for path,sha in manifest.items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest()!=sha:
            raise ValueError('S49 material differs')
    ref=json.loads((S50/("conditional_"+stage+".json")).read_text())
    baseline={(r['model'],r['id']):r["probabilities"]["full"]["H"] for r in ref["rows"]}
    lex=Lexicon(tok)
    project=Projection(tok)
    profiles,levels={},{}
    rows=[]
    for stem in STAGES[stage]:
        for item in read(root/(stem+".jsonl")):
            lang=item["id"][:2]
            if lang not in profiles:
                path=folder/(lang+"_weights.json")
                profiles[lang]=get_profile(path)
                controls=json.loads((HERE/(lang+".json")).read_bytes())
                if hashlib.sha256(path.read_bytes()).hexdigest()!=controls['weights']:
                    raise ValueError('wrong weights')
                levels[lang]=controls["levels"]
            check_text(tok,item,questions[item["id"]])
            with np.load(root/item["file"],allow_pickle=False) as data:
                history=verify_rows(data,item)
            out=replay(item,history,project,lex,stage,profiles[lang],levels[lang])
            if out['values']['H']['raw']!=baseline[item['model'],item['id']]:
                raise ValueError('S50 counts differ')
            rows.append(out)
            print(item["file"],len(rows),flush=True)
    if len(rows)!=len(baseline) or len({(r['model'],r['id']) for r in rows})!=len(baseline):
        raise ValueError("missing item")
    if stage=='cpu':
        prior=json.loads((S53/'cpu.json').read_text())
        for old,new in zip(prior['rows'],rows,strict=True):
            for br in ('H','mask'):
                if old["values"][br]!=new["values"][br]:
                    raise ArithmeticError('different matched S53 sensitivity')
    out=dict(stage=stage,repeats=REPEATS,summary=summary(rows,REPEATS),rows=rows)
    (HERE/(stage+".json")).write_text(json.dumps(out,sort_keys=True,allow_nan=False,indent=2)+"\n")
    for group,data in out["summary"].items():
        print(group,[(k,[round(100*data[k][str(a)][p]["worst"],2) for a in ALPHAS for p in ("raw","adjusted")])
                     for k in METHODS])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=STAGES)
    cli.add_argument("folder",type=Path)
    cli.add_argument("tok",type=Path)
    args=cli.parse_args()
    run(args.stage,args.folder,vocabulary(args.tok))
