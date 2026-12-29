"""Replay S49 with the S62-B envelope, reusing verified S62 control values."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from research.conditional_pivot_s62.factor import Conditional
from research.conditional_pivot_s62.replay import S49,apply,draw,summary
from research.trace_s49.audit import check_text,verify_rows
from research.trace_s49.blind import read
from research.pivot_overlap.replay import Filtered
from research.word_pivots.replay import label,REPEATS,STAGES
from research.word_pivots.batch import ALPHAS
from wassermark.lexical_pivot import Lexicon
from wassermark.pivot_sampling import Projection
from wassermark.prose_generate import vocabulary
from .partition import load
from .radial import Radial
from .batch import HERE

METHODS=("H","mask","conditional","radial")


def simulate(stage,item,history,profile,lex,project,cuts,prior):
    terms,edges,lookup=draw(item,history,project,lex,stage,profile,REPEATS)
    raw=[lookup[w,(h,)] for w,h in profile.labels]
    tag=stage+"/"+item["model"]+"/"+item["id"]
    seed=int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8],"big")
    extra=profile.extras(REPEATS,[620519,seed])
    field=Radial(profile,raw,extra)
    if not field.valid.all():
        raise ValueError('extreme cell')
    matched=Filtered(terms,edges,lookup.__getitem__,set())
    if (prior['model']!=item["model"] or prior["id"]!=item["id"] or prior['words']!=len(terms)
            or label(matched.report(ALPHAS,REPEATS))!=prior["values"]['H']['raw']):
        raise ValueError('different matched S62 draws')
    env=Conditional(field,lookup.__getitem__).evaluate(terms,[e.group for e in edges])
    levels=[*ALPHAS,*(v[str(a)] for v in cuts.values() for a in ALPHAS)]
    passed=apply(env,levels,REPEATS)
    adjusted={key:label(passed[2*i:2*i+2]) for i,key in enumerate(cuts,1)}
    radial=dict(n=len(set(e.group for e in edges)),raw=label(passed[:2]),adjusted=adjusted)
    return dict(prior,values=dict(prior["values"],radial=radial))


def run(stage,folder,tok):
    root=S49/"evidence"/stage
    questions={r["id"]:r for r in read(S49/"questions.jsonl")}
    manifest=json.loads((S49/("audit_"+stage+".json")).read_text())["files"]
    for path,sha in manifest.items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest()!=sha:
            raise ValueError('S49 material differs')
    ref=json.loads((HERE.parent/(stage+".json")).read_text())
    lex=Lexicon(tok)
    project=Projection(tok)
    profiles,levels={},{}
    rows=[]
    for stem in STAGES[stage]:
        for item in read(root/(stem+".jsonl")):
            lang=item["id"][:2]
            if lang not in profiles:
                path=folder/(lang+"_leaves.json")
                profiles[lang]=load(folder,lang)
                controls=json.loads((HERE/(lang+".json")).read_bytes())
                if hashlib.sha256(path.read_bytes()).hexdigest()!=controls['partition']:
                    raise ValueError('wrong partition')
                levels[lang]=controls["levels"]["radial"]
            check_text(tok,item,questions[item["id"]])
            with np.load(root/item["file"],allow_pickle=False) as data:
                history=verify_rows(data,item)
            rows.append(simulate(stage,item,history,profiles[lang],lex,project,levels[lang],ref["rows"][len(rows)]))
            print(item["file"],len(rows),flush=True)
    if len(rows)!=len(ref["rows"]) or ref["repeats"]!=REPEATS:
        raise ValueError('different panel size')
    total=summary(rows,REPEATS,METHODS)
    for group,data in total.items():
        for k in METHODS[:-1]:
            if data[k]!=ref["summary"][group][k]:
                raise ValueError("S62 baseline changed")
        print(group,[(k,[round(100*data[k][str(a)][p]["worst"],2) for a in ALPHAS for p in ("raw","adjusted")])
                     for k in METHODS])
    out=dict(stage=stage,repeats=REPEATS,summary=total,rows=rows)
    (HERE/(stage+".json")).write_text(json.dumps(out,sort_keys=True,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=STAGES)
    cli.add_argument('folder',type=Path)
    cli.add_argument('tok',type=Path)
    args=cli.parse_args()
    run(args.stage,args.folder,vocabulary(args.tok))
