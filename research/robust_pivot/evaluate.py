"""S52. Compute all four score laws on the same recorded conditional key."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from research.trace_s49.audit import check_text, verify_rows
from research.trace_s49.blind import read
from research.word_pivots.batch import ALPHAS, required
from research.word_pivots.replay import Posterior, REPEATS, SIZES, STAGES, all_edges
from wassermark.lexical_pivot import Lexicon
from wassermark.pivot_sampling import Projection
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import cutoffs
from wassermark.wordcode import MIN_WORDS
from .robust import D, critical, frequencies, profiles

HERE = Path(__file__).parent
NAMES = ("F","B","L","G")


def exposures(lex,tok,source,stage):
    projector = Projection(tok)
    jobs = {j["id"]:j for j in read(HERE.parent/"trace_s49/questions.jsonl")}
    count = 0
    for stem in STAGES[stage]:
        for row in read(source/(stem+".jsonl")):
            check_text(tok,row,jobs[row["id"]])
            with np.load(source/row["file"],allow_pickle=False) as data:
                steps = verify_rows(data,row)
            terms,edges = lex.edges(row["text"])
            available = {e for edge in all_edges(edges) for e in edge.features()}
            post = Posterior(available)
            for i,s in enumerate(steps):
                if s.ready:
                    codes = projector.project(s.prefix,s.options)[2]
                    post.visit(i,codes,s.prob,s.selected)
            yield row,terms,edges,post
            count += 1
    if count!={"cpu":12,"fastcpu":12,"ar4":48,"paired":24}[stage]:
        raise ValueError("Missing or repeated records")


def train(lex,tok,source):
    counts = np.zeros(25,dtype=int)
    wins = seen = 0
    counts[0] = 1  # positive density in every bin
    for _,_,edges,post in exposures(lex,tok,source,"cpu"):
        for feature in sorted({e.features()[0] for e in edges}):
            history = post.exposure.get(feature,[])
            bucket = 0
            if len(history)==1 and history[0][2]:
                wins += 1
                bucket = min(24,max(0,int(round(-4*math.log2(history[0][1])))))
            counts[bucket] += 1
            seen += 1
    return dict(counts=counts.tolist(),groups=seen,single_wins=wins)


def head_tables(row,post,stage,edges):
    ident = stage+"/"+row["model"]+"/"+row["id"]
    seed = int.from_bytes(hashlib.sha256(ident.encode()).digest()[:8],"big")
    rng = np.random.default_rng([501007,seed])
    times = rng.exponential(size=(row["decisions"],REPEATS))
    noise = {e:rng.exponential(size=REPEATS) for e in sorted(post.features)}
    results = post.simulate(times,noise,reuse=True)
    return {edge.group:results[edge.features()[0]] for edge in edges}


def ranges(edges):
    """Every remaining-size count and list of simultaneous contributions lost.

    For H the score of any surviving group is unchanged by additions. Deletion
    can only be easier than the substitution bound when the remaining length
    is eligible, because it adds at most one known group.
    """
    keys = [edge.group for edge in edges]
    n = len(set(keys))
    where = {group:i for i,group in enumerate(dict.fromkeys(keys))}
    freq = Counter(keys)
    changes = {n:{(n,n)},n+1:{(n,n)}}  # indices n are zero padding
    for i in range(len(keys)):
        choices = [keys[i:i+1]]
        if i+1<len(keys):
            choices.append(keys[i:i+2])
        for picked in choices:
            lost = [where[g] for g,r in Counter(picked).items() if r==freq[g]]
            pair = tuple(sorted(lost)+[n]*(2-len(lost)))
            # The two original endpoint substitutions are weaker than this
            # insertion bound on the same single removed edge.
            changes.setdefault(n-len(lost)+2,set()).add(pair)
    return where,changes


def test_scores(values,changes,length,cut):
    n,repeats = values.shape
    total = values.sum(axis=0,dtype=np.int64)
    clean = np.stack([total>=cut(n,level) for level in ALPHAS])
    stable = clean.copy()
    if length<MIN_WORDS:
        clean[:] = False
    if length<=MIN_WORDS:
        stable[:] = False
    else:
        padded = np.vstack([values,np.zeros(repeats,dtype=np.int64)])
        for k,options in changes.items():
            a,b = np.array(list(options)).T
            left = total-np.max(padded[a]+padded[b],axis=0)
            for j,level in enumerate(ALPHAS):
                stable[j] &= left>=cut(k,level)
    return np.stack([clean,stable],axis=1)


def compare(terms,edges,fields,grids):
    results = {}
    frequency = {k:frequencies(t) for k,t in grids.items()}
    for label,length in [("full",len(terms)),*((str(x),x) for x in SIZES if len(terms)>=x)]:
        where,changes = ranges(edges[:max(0,length-1)])
        u = np.asarray([fields[g] for g in where],dtype=np.int64).reshape(-1,REPEATS)
        bins = u>>(52-int(math.log2(D)))
        results[label] = {}
        for profile in NAMES:
            if profile=="F":
                z = np.searchsorted(cutoffs(3),u,side="right")
                flags = test_scores(z,changes,length,required)
            else:
                z = grids[profile][bins]
                flags = test_scores(z,changes,length,lambda n,a:critical(frequency[profile],n,a))
            results[label][profile] = {f"{a:g}":dict(clean=int(m[0].sum()),worst=int(m[1].sum()))
                                       for a,m in zip(ALPHAS,flags,strict=True)}
    return results


def save(name,data):
    (HERE/name).write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")


def run(tok,source,stage,init):
    lex = Lexicon(tok)
    if init:
        if stage!="cpu":
            raise ValueError("Training is restricted to S49-C")
        model = train(lex,tok,source)
        grids,meta = profiles(model["counts"])
        model.update(meta)
        model["histograms"] = {k:frequencies(x) for k,x in grids.items()}
        save("fit.json",model)
    else:
        model = json.loads((HERE/"fit.json").read_bytes())
        grids,meta = profiles(model["counts"])
        if any(list(frequencies(x))!=model["histograms"][k] for k,x in grids.items()):
            raise ValueError("Different score law")
    previous = json.loads((HERE.parent/"word_pivots"/("conditional_"+stage+".json")).read_bytes())
    original = {(row["model"],row["id"]):row["probabilities"] for row in previous["rows"]}
    output = []
    for row,terms,edges,post in exposures(lex,tok,source,stage):
        fields = head_tables(row,post,stage,edges)
        result = compare(terms,edges,fields,grids)
        h = original[row["model"],row["id"]]
        for label,info in result.items():
            for level,pair in info["F"].items():
                if any(h[label]["H"][level][k]!=v for k,v in pair.items()):
                    raise ValueError("Mismatch with S50-H")
        output.append(dict(model=row["model"],id=row["id"],probabilities=result))
        print(row["file"],[(k,result["full"][k]["0.01"]["worst"]) for k in NAMES],flush=True)
    save("results_"+stage+".json",dict(rows=output,stage=stage,repeats=REPEATS))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=STAGES)
    cli.add_argument('source',type=Path)
    cli.add_argument('tokenizer')
    cli.add_argument('--fit',action='store_true')
    arg = cli.parse_args()
    run(vocabulary(arg.tokenizer),arg.source,arg.stage,arg.fit)
