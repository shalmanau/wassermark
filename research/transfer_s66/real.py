"""S66: independently read the actual S55 and S60 CPU/GPU texts."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from research.conditional_pivot_s62.beta.partition import load
from research.conditional_pivot_s62.beta.radial import Radial,auxiliary
from research.conditional_pivot_s62.factor import Conditional
from research.live_trial_s55.evaluate import packet,read
from research.trace_s49.cpu import save
from research.word_boundary.score import variations
from wassermark.lexical_pivot import Table,Lexicon,Reader,sample_key,WEIGHTS
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import tail
from .run import ALPHAS,HERE,RULES,secret


class Masked(Table):
    """Keep the original word indices and bridge, ignore the same groups as S53."""
    def __init__(self,terms,edges,lookup,skip):
        super().__init__(terms,edges,WEIGHTS["H"],lookup)
        self.skip=skip
        self.groups={k:v for k,v in self.groups.items() if k not in skip}
        self.scores={k:v for k,v in self.scores.items() if k not in skip}
        self.n=len(self.groups)
        self.s=sum(self.scores.values())
        if self.loss!=0:
            raise ValueError("unexpected penalty")

    def changed(self,remove,create=None):
        keep=[i for i in remove if self.edges[i].group not in self.skip]
        if create and create.group in self.skip:
            create=None
        return super().changed(keep,create)


class ReaderSet:
    def __init__(self,profile,lex,key,lang):
        self.lang,self.lex=lang,lex
        self.skip=profile.index
        self.fn=sample_key(secret(key))
        raw=[[self.fn((w,(h,)))] for w,h in profile.labels]
        extra=auxiliary(key,len(profile.size))[:,None]
        field=Radial(profile,raw,extra)
        if not field.valid[0]:
            raise ValueError('extreme cell')
        self.reader=Conditional(field,lambda e:np.array([self.fn(e)]))
        self.base=Reader(lex,secret(key),mode="H")

    def read(self,text):
        original=self.base.certify(text)
        terms,edges=self.lex.edges(text)
        masked=Masked(terms,edges,self.fn,self.skip).certificate()
        envelope=self.reader.evaluate(terms,[e.group for e in edges])
        bound=max(tail(int(n),int(v[0])) for cases in envelope.values() for n,v in cases.items())
        result={"H":dict(worst=original.worst),"mask":dict(worst=masked.worst),"radial":dict(worst=bound)}
        for name,value in variations(text,self.lang).items():
            terms,edges=self.lex.edges(value)
            x,y=self.reader.detect([e.group for e in edges])
            result["radial"][name]=tail(x,int(y[0]))
            result["mask"][name]=Masked(terms,edges,self.fn,self.skip).clean()
            result["H"][name]=self.base.detect(value)
        for data in result.values():
            if data["clean"]!=data["retype"] or max(data.values())!=data["worst"]:
                raise ValueError("failed certificate or normalization")
        return result


def trials(source,base,models):
    if source=="s55":
        for model,stage in (("ar4","gate"),("ar4","complete"),("fast","gate")):
            root=HERE.parent/"live_trial_s55"
            tag=model+"_"+stage
            yield root,tag,list(packet(root/"evidence",model,stage))
    else:
        from research.grounded_s60.audit import packets
        for model in ("ar4","paired"):
            root=HERE.parent/"grounded_s60"
            label=model+"_gate"
            items,meta=packets(base/model/'profile',models,model,"gate")
            if read(root/("audit_"+label+".json"))!=meta:
                raise ValueError("S60 audit mismatch")
            yield root,label,items


def count(rows,controls):
    parts=defaultdict(list)
    for row in rows:
        parts["-".join(row[k] for k in ("model","lang","mode","arm"))].append(row)
    summary={}
    for name,panel in parts.items():
        stats=dict(n=len(panel),joint=sum(row["good"] for row in panel))
        for rule in RULES:
            by={}
            for alpha in ALPHAS:
                counts={}
                for mode in ("raw","adjusted"):
                    hits=defaultdict(int)
                    for row in panel:
                        response=row["values"][rule]
                        cut=controls[row["lang"]]["runs"][str(row["key"])][rule]["levels"][str(alpha)]
                        if mode=="raw":
                            cut=alpha
                        for kind,p in response.items():
                            stayed=bool(p<=cut and response["clean"]<=cut)
                            hits[kind]+=stayed
                            hits[kind+"_quality"]+=stayed and row["good"]
                    counts[mode]=dict(hits)
                by[str(alpha)]=counts
            stats[rule]=by
        summary[name]=stats
    return summary


def run(source,profiles,tok,base=None,models=None):
    if source=="s60" and (base is None or models is None):
        raise ValueError("S60 requires verified source directories and tokenizers")
    lex=Lexicon(vocabulary(tok))
    controls={l:read(HERE/(l+".json")) for l in ("ru","en")}
    @lru_cache(maxsize=6)
    def readers(lang,key):
        p=profiles/(lang+"_leaves.json")
        ref=read(HERE.parent/"conditional_pivot_s62"/"beta"/(lang+".json"))
        if hashlib.sha256(p.read_bytes()).hexdigest()!=ref["partition"]:
            raise ValueError("profile drift")
        return ReaderSet(load(profiles,lang),lex,key,lang)
    rows=[]
    for root,label,items in trials(source,base,models):
        scores=read(root/("scores_"+label+".json"))
        judges=read(root/("quality_"+label+".json"))
        for tag,job,item in items:
            key,lang=job["key"],job["lang"]
            data=readers(lang,key).read(item["text"])
            if data["H"]!=scores[tag]["measures"]["pivot"]["values"]:
                raise ValueError("S50 baseline differs")
            rows.append(dict(tag=tag,label=label,model=item['model'],lang=lang,key=key,arm=item["arm"],
                             good=all(judges[str(i)]["rows"][tag]["marks"]=="11111" for i in (1,2)),
                             mode=item.get("mode","base"),values=data))
    report=count(rows,controls)
    totals={m:sum(r[m]["0.01"]["adjusted"]["worst"] for k,r in report.items()
                 if k.endswith("-pivot")) for m in RULES}
    summary=dict(rows=rows,summary=report,totals=totals,passed=(totals["radial"]>=totals["mask"]) if source=="s60" else None)
    if len(rows)!=(32 if source=="s55" else 64):
        raise ValueError("incomplete")
    save(HERE/(source+".json"),summary)
    print(source,totals)
    for name,v in report.items():
        print(name,v['n'],[(m,[v[m][str(a)][mode]["worst"] for a in ALPHAS for mode in ("raw","adjusted")]) for m in RULES])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",choices=("s55","s60"))
    cli.add_argument("profiles",type=Path)
    cli.add_argument("tok",type=Path)
    cli.add_argument("--base",type=Path)
    cli.add_argument("--models",type=Path)
    run(**vars(cli.parse_args()))
