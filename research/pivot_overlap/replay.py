"""Re-use S50-H clock draws exactly. Drop selected heads only at read time."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.trace_s49.audit import check_text, verify_rows
from research.trace_s49.blind import read
from research.word_pivots.batch import ALPHAS, RULES, Matrix, required
from research.word_pivots.replay import Posterior, REPEATS, STAGES, all_edges, label
from wassermark.lexical_pivot import Lexicon, WEIGHTS
from wassermark.pivot_sampling import Projection
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import MIN_WORDS

HERE = Path(__file__).parent


class Filtered(Matrix):
    """Fixed skip set. Keep the original text so positions and bridges do not move."""
    def __init__(self,terms,edges,lookup,skip):
        super().__init__(terms,edges,WEIGHTS["H"],lookup)
        self.skip = skip
        self.groups = {k:v for k,v in self.groups.items() if k not in skip}
        self.scores = {k:v for k,v in self.scores.items() if k not in skip}
        self.n = len(self.groups)
        self.s = sum(self.scores.values())

    def changed(self,remove,create=None):
        keep = [i for i in remove if self.edges[i].group not in self.skip]
        if create and create.group in self.skip:
            create = None
        return super().changed(keep,create)

    def report(self,levels,repeats):
        # New groups have nonnegative scores. At most "extra" survive the
        # filter and are new. More groups are always worse for a given sum.
        limits = {k:{self.n:self.s} for k in ("ins","del","sub")}
        for kind,(n,s),extra in self.changes():
            g = n+extra
            old = limits[kind]
            old[g] = np.minimum(old.get(g,s),s)
        answer = np.zeros((len(levels),len(RULES),repeats),dtype=bool)
        if len(self.terms)<MIN_WORDS:
            return answer
        for i,alpha in enumerate(levels):
            if alpha<=0:
                continue
            answer[i,0] = self.s>=required(self.n,alpha)
            for k,kind in enumerate(("del","sub","ins"),1):
                answer[i,k] = True
                for n,s in limits[kind].items():
                    answer[i,k] &= s>=required(n,alpha)
            if len(self.terms)==MIN_WORDS:
                answer[i,1] = False
            answer[i,-1] = answer[i,:-1].all(0)
        return answer


def replay(item,records,project,lex,stage,skip,thresholds,repeats=REPEATS):
    terms,edges = lex.edges(item["text"])
    features = {e for edge in all_edges(edges) for e in edge.features()}
    post = Posterior(features)
    for i,s in enumerate(records):
        if s.ready:
            _,_,events = project.project(s.prefix,s.options)
            post.visit(i,events,s.prob,s.selected)
    ident = stage+"/"+item["model"]+"/"+item["id"]
    seed = int.from_bytes(hashlib.sha256(ident.encode()).digest()[:8],"big")
    rng = np.random.default_rng([501007,seed])
    times = rng.exponential(size=(len(records),repeats))
    noise = {e:rng.exponential(size=repeats) for e in sorted(features)}
    lookup = post.simulate(times,noise,reuse=True).__getitem__
    result = {}
    for branch,mask in (("H",set()),("mask",skip)):
        table = Filtered(terms,edges,lookup,mask)
        levels = [*ALPHAS, *(v[str(a)] for v in thresholds[branch].values() for a in ALPHAS)]
        passed = table.report(levels,repeats)
        if branch=="H":
            baseline = Matrix(terms,edges,WEIGHTS["H"],lookup).evaluate(repeats)
            if not np.array_equal(baseline,passed[:len(ALPHAS)]):
                raise ArithmeticError("different conditional S50-H result")
        adjusted = {key:label(passed[2*i:2*i+2])
                    for i,key in enumerate(thresholds[branch],1)}
        result[branch] = dict(n=table.n,raw=label(passed[:2]),adjusted=adjusted)
    return dict(words=len(terms),model=item["model"],id=item["id"],values=result)


def summary(rows,repeats):
    total = {}
    for name in sorted(set(r["model"]+"-"+r["id"][:2]+"-"+r["id"].split("-")[-1] for r in rows)):
        model,lang,style = name.split("-")
        group = [r for r in rows if r["model"]==model and r["id"].startswith(lang)
                 and r["id"].endswith(style)]
        if len(group)!=12:
            raise ValueError("all twelve questions required")
        frame = dict(questions=len(group))
        for branch in ("H","mask"):
            q = [r["values"][branch] for r in group]
            stats = {"n":sum(r["n"] for r in q)}
            for a in map(str,ALPHAS):
                raw = {k:sum(r["raw"][a][k] for r in q)/(len(q)*repeats) for k in RULES}
                adj = {k:float(np.mean([v[a][k] for r in q for v in r["adjusted"].values()])/repeats)
                       for k in RULES}
                stats[a] = dict(raw=raw,adjusted=adj)
            frame[branch] = stats
        total[name] = frame
    return total


def run(stage,root,folder,tok,path):
    questions = {r["id"]:r for r in read(HERE.parent/"trace_s49"/"questions.jsonl")}
    lex = Lexicon(tok)
    project = Projection(tok)
    blocks,levels = {},{}
    rows = []
    for stem in STAGES[stage]:
        for item in read(root/(stem+".jsonl")):
            lang = item["id"][:2]
            if lang not in blocks:
                blocks[lang] = set(map(tuple,json.loads((folder/(lang+"_list.json")).read_bytes())))
                levels[lang] = json.loads((HERE/(lang+".json")).read_bytes())["levels"]
            check_text(tok,item,questions[item["id"]])
            with np.load(root/item["file"],allow_pickle=False) as data:
                steps = verify_rows(data,item)
            rows.append(replay(item,steps,project,lex,stage,blocks[lang],levels[lang]))
            print(item["file"],len(rows),flush=True)
    expected = {"cpu":12,"ar4":48,"paired":24}[stage]
    if len(set((r["model"],r["id"]) for r in rows))!=expected or len(rows)!=expected:
        raise ValueError("incomplete or duplicated input")
    result = dict(repeats=REPEATS,stage=stage,summary=summary(rows,REPEATS),rows=rows)
    path.write_text(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n")
    for group,data in result["summary"].items():
        print(group,[(k,[round(data[k]["0.01"][p]["worst"],4) for p in ("raw","adjusted")])
                     for k in ("H","mask")])


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=STAGES)
    cli.add_argument("root",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("tok")
    cli.add_argument("out",type=Path)
    opt = cli.parse_args()
    run(opt.stage,opt.root,opt.folder,vocabulary(opt.tok),opt.out)
