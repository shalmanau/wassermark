"""Count every assigned trial. For paired comparisons the unit is one question."""
from __future__ import annotations

import argparse
from itertools import combinations
import hashlib
from pathlib import Path
import statistics

from scipy.stats import binomtest

from .evaluate import read,packet,HERE
from .generate import save

LEVELS=(.01,.001)
RULES=('C','F','L','E','R','CF','LER','CFLER')


def criterion(mark,rule):
    return all(mark["CFLER".index(letter)]=='1' for letter in rule)


def count(marked):
    marked=list(marked)
    return {rule:sum(criterion(v,rule) for v in marked) for rule in RULES}


def row_data(record,score,marks):
    if (len(marks)!=2 or not all(len(m)==5 and set(m)<={'0','1'} for m in marks)
            or not marks[0] or not score['measures']):
        raise ValueError('incomplete item')
    matches=''.join(a if a==b else '0' for a,b in zip(*marks,strict=True))
    out=dict(row=record,marks=marks,both=matches,score=score)
    for name,val in score['measures'].items():
        if name!=record['arm'] and record['arm']!='plain':
            raise ValueError('wrong detector')
        for view in ('calibrated','values','normalized'):
            if view in val and not all(0<=p<=1 for p in val[view].values()):
                raise ValueError('invalid p-value')
    return out


def get_quality(items):
    return dict(first=count(v['marks'][0] for v in items),second=count(v['marks'][1] for v in items),
                both=count(v['both'] for v in items),
                agree={r:sum(criterion(v['marks'][0],r)==criterion(v['marks'][1],r)
                             for v in items) for r in RULES})


def tests(items):
    results={}
    for name,template in items[0]["score"]['measures'].items():
        data=[v["score"]['measures'][name] for v in items]
        values = {k:statistics.median(v[k] for v in data) for k in ('read_ms','check_ms') if k in template}
        for view in ('values','calibrated','normalized'):
            if view not in template:
                continue
            values[view]={}
            for alpha in LEVELS:
                scope={}
                for edit in template[view]:
                    hit=[row[view][edit]<=alpha for row in data]
                    stable=[success and r[view]["clean"]<=alpha for r,success in zip(data,hit,strict=True)]
                    scope[edit]={'pass':sum(hit),'original_and_edit':sum(stable)}
                    for required in ("CF","CFLER"):
                        quality=[criterion(v["both"],required) for v in items]
                        scope[edit][required]=sum(h and q for h,q in zip(hit,quality,strict=True))
                        scope[edit]["stable_"+required]=sum(h and q for h,q in zip(stable,quality,strict=True))
                values[view][str(alpha)]=scope
        results[name]=values
    return results


def describe(items):
    rows=[v['row'] for v in items]
    n=len(rows)
    if n==0 or len({r['arm'] for r in rows})!=1 or len({r['id'] for r in rows})!=n:
        raise ValueError('missing or duplicate question')
    ts={k:sum(r[k] for r in rows) for k in ('tokens','decisions','forwards','masked','capped','partial','sampler_s','race_s')}
    if all('seconds' in r for r in rows):
        ts["seconds"]=sum(r['seconds'] for r in rows)
        ts["tokens_per_second"]=ts['tokens']/ts['seconds']
    if all('max_rss_kib' in r for r in rows):
        ts["max_rss_kib"]=max(r['max_rss_kib'] for r in rows)
    words=[v['score']['nwords'] for v in items]
    ts['words']={'median':statistics.median(words),'min':min(words),'max':max(words),
                 'sd':statistics.stdev(words) if n>1 else None}
    return dict(n=n,quality=get_quality(items),measures=tests(items),runtime=ts)


def difference(left,right):
    if not left or set(left)!=set(right):
        raise ValueError('paired comparison requires equal task sets')
    a=sum(left[i] and not right[i] for i in left)
    b=sum(right[i] and not left[i] for i in left)
    return dict(n=len(left),left_only=a,right_only=b,delta=(a-b)/len(left),
                p=binomtest(a,a+b).pvalue if a+b else 1.)


def contrasts(groups):
    output={}
    for l,r in combinations(sorted(groups),2):
        a,b=groups[l],groups[r]
        t={}
        for rule in RULES:
            aa,bb=({v['row']['id']:criterion(v['both'],rule) for v in part} for part in (a,b))
            t[rule]=difference(aa,bb)
        if 'plain' not in (l,r):
            for alpha in LEVELS:
                for edit in ('clean','retype','replace','insert','delete','worst'):
                    if edit=='worst' and {l,r}!={'pivot','tracks'}:
                        continue
                    for req in ('','CFLER'):
                        def bits(rows):
                            def hit(x):
                                p=x['score']['measures'][x['row']['arm']]['values']
                                return max(p['clean'],p[edit])<=alpha
                            return {x['row']['id']:hit(x) and criterion(x['both'],req) for x in rows}
                        t[f"{alpha}.{edit}.{req or 'raw'}"]=difference(bits(a),bits(b))
        output[l+'-'+r]=t
    return output


def report(model,stages):
    byarm={}
    for stage in stages:
        label=model+'_'+stage
        profile=read(HERE/("scores_"+label+".json"))
        quality=read(HERE/("quality_"+label+".json"))
        root=HERE/'evidence'
        meta=read(root/model/stage/'run.json')
        if meta["generator"]!=hashlib.sha256((HERE/"generate.py").read_bytes()).hexdigest():
            raise ValueError('generator changed')
        rows=list(packet(root,model,stage))
        tags={tag for tag,_,_ in rows}
        if set(profile)!=tags or any(set(q["rows"])!=tags for q in quality.values()):
            raise ValueError("unscored row")
        for tag,job,row in rows:
            marks=[quality[str(i)]['rows'][tag]['marks'] for i in (1,2)]
            byarm.setdefault(row['arm'],[]).append(row_data(row,profile[tag],marks))
    arms={arm:describe(group) for arm,group in byarm.items()}
    return dict(model=model,stages=stages,arms=arms,contrasts=contrasts(byarm))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model',choices=('ar4','fast'))
    cli.add_argument('stage',choices=('gate','complete','compare'))
    a=cli.parse_args()
    stages=['gate','complete','compare']
    summary=report(a.model,stages[:stages.index(a.stage)+1])
    save(HERE/('report_'+a.model+'_'+a.stage+'.json'),summary)
    for arm,q in summary['arms'].items():
        t=q["runtime"]
        print(arm,q['n'],q['quality']['both'],t['tokens'],round(t['seconds'],1),round(t['tokens_per_second'],3))
        if arm in ('plain','pivot'):
            for view in ('values','calibrated'):
                t=q['measures']['pivot'][view]
                print(view,[[t[str(alpha)][k]['original_and_edit'] for k in ('clean','replace','insert','delete','worst')] for alpha in LEVELS])
