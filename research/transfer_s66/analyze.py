"""S66 reporting. Same keys within each paired assessment and bootstrap."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from research.trace_s49.cpu import save
from .run import ALPHAS, FRESH, HERE, KEYS, RULES


def summary(values,alpha):
    return dict(mean=float(values.mean()),sd=float(values.std(ddof=1)),
                q90=float(np.quantile(values,.90)),q95=float(np.quantile(values,.95)),
                maximum=float(values.max()),over_double=int((values>2*alpha).sum()),
                n=len(values))


def compare(a,b,resamples):
    sd=float(a.std(ddof=1))
    other=float(b.std(ddof=1))
    if sd==0.:
        raise ValueError('zero reference variance')
    orig=a[resamples].std(axis=1,ddof=1)
    new=b[resamples].std(axis=1,ddof=1)
    if np.min(orig)<=0:
        raise ValueError("degenerate bootstrap")
    def interval(v):
        return np.quantile(v,[.025,.975]).tolist()
    return dict(mean_delta=float(b.mean()-a.mean()),mean_interval=interval((b-a)[resamples].mean(axis=1)),
                sd_delta=other-sd,sd_interval=interval(new-orig),
                reduction=1.-other/sd,interval=interval(1.-new/orig))


def verify(data,lang):
    prior=json.loads((HERE.parent/"conditional_pivot_s62"/"beta"/(lang+".json")).read_text())
    meta=data['meta']
    for name,value in meta["hashes"].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=value:
            raise ValueError("generation script changed")
    keys=[*KEYS[lang],*FRESH]
    if (meta["lang"]!=lang or meta['keys']!=keys or set(data["runs"])!=set(map(str,keys))):
        raise ValueError("incomplete set of keys")
    for key,out in data["runs"].items():
        if set(out)!=set(RULES):
            raise ValueError("incomplete report")
        for rule,r in out.items():
            if int(key) in KEYS[lang] and r['levels']!=prior['levels'][rule][key]:
                raise ValueError('different cutoffs for the reference keys')
            for name,t in r["trials"].items():
                n=meta["corpus"]["parts"][name]["n"]
                for a,p in t.items():
                    if not (0<=p['adjusted']<=p['raw']<=n and r["levels"][a]<=float(a)):
                        raise ValueError('invalid alarm count')


def scores(data):
    parts=data["meta"]["corpus"]["parts"]
    sources={}
    rng=np.random.default_rng(660607)
    boot=rng.integers(0,len(FRESH),size=(4096,len(FRESH)))
    for name,part in parts.items():
        if name.startswith('fit_'):
            continue
        n=part['n']
        table={}
        for alpha in ALPHAS:
            by={}
            for mode in ('raw','adjusted'):
                methods={}
                identity={}
                for rule in RULES:
                    columns=[data['runs'][str(k)][rule]['trials'][name][str(alpha)][mode] for k in FRESH]
                    methods[rule]=np.array(columns)/n
                    identity[rule]=[k for k,value in zip(FRESH,columns,strict=True) if value==max(columns)]
                info={r:dict(summary(v,alpha),max_keys=identity[r]) for r,v in methods.items()}
                for left,right in (('H','radial'),('mask','radial'),('H','mask')):
                    info[left+'_'+right]=compare(methods[left],methods[right],boot)
                by[mode]=info
            table[str(alpha)]=by
        sources[name]=dict(n=n,summary=table)
    return sources


def gates(sources):
    if len(sources)!=4:
        raise ValueError("all panels required")
    result={}
    for alpha,target,cap in (('0.01',.20,.02),('0.001',.10,.003)):
        values=[p['summary'][alpha] for p in sources.values()]
        d=[v["raw"]["H_radial"]["reduction"] for v in values]
        p=[v["adjusted"]["radial"]["q95"] for v in values]
        result[alpha]=dict(spread=sum(x>=target for x in d)>=3 and min(d)>=-.10,
                           transfer=max(p)<=cap)
    return result


def display(sources,mode):
    rows=["| Выборка | Порог | H | Маска | По группам | Снижение SD к H | q95 по группам |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    def percent(v):
        return f"{100*v:.3f}".replace(".",",")
    def change(v):
        return f"{100*v:.1f}".replace(".",",")
    for name,p in sources.items():
        for a in map(str,ALPHAS):
            h=p['summary'][a][mode]
            pair=h["H_radial"]
            values=[percent(h[k]['mean'])+" ± "+percent(h[k]['sd']) for k in RULES]
            ci="["+", ".join(change(v)+"%" for v in pair["interval"])+"]"
            rate="1%" if a=="0.01" else "0,1%"
            rows.append("| "+" | ".join([name,rate,*values,change(pair["reduction"])+"% "+ci,
                                          percent(h['radial']['q95'])])+" |")
    return "\n".join(rows)


def run(folder):
    sources={}
    for lang in ('ru','en'):
        panel=json.loads((folder/(lang+"-output.json")).read_bytes())
        verify(panel,lang)
        sources.update(scores(panel))
        save(HERE/(lang+".json"),panel)
    gate=gates(sources)
    save(HERE/"summary.json",dict(gate=gate,sources=sources))
    print(gate)
    print(display(sources,"raw"))
    print(display(sources,"adjusted"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    run(cli.parse_args().folder)
