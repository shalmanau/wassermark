"""S19w. Finite, exhaustive certification of one edit to a normalized word."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
import re
import time
import unicodedata

import numpy as np

from wassermark.relation_payload import (
    ANIMALS, NAMES, CITIES, MUSIC, COLORS, _entity, _PART, _WORD, _WEAK,
    RelationGame, extract_graph, mentions,
)
from .tasks import cases, HERE, PROMPTS
from .evaluate import check_rows

REPS = tuple(s.casefold() for s in (*ANIMALS,*NAMES,*CITIES,*MUSIC,*COLORS,"and","zzplain"))
PUNCT = {x for x in _WEAK if not x.isalpha()}
ACTIONS = ("sub","del","ins")
ALL = (1<<100)-1
MASK8 = sum(1<<(10*i+k) for i in range(8) for k in range(8))


def encode(word):
    if word in _WEAK:
        return 50
    pair = _entity(word)
    return 51 if pair is None else 10*pair[0]+pair[1]


def masks(graph):
    return tuple(sum(1<<(a*10+b) for a,b in col) for col in graph)


def merge(parts):
    a=b=c=d=0
    for i,j,k,l in parts:
        a |= i
        b |= j
        c |= k
        d |= l
    return (a,b,c,d)


def canonical_text(seq):
    return " ".join(REPS[i] for i in seq)


def edits(seq,fixed,action):
    for i in range(len(seq)+int(action=="ins")):
        if action!="ins" and i in fixed:
            continue
        if action=="del":
            yield seq[:i]+seq[i+1:]
        else:
            tail = seq[i+int(action=="sub"):]
            for j in range(len(REPS)):
                yield seq[:i]+(j,)+tail


@lru_cache(maxsize=16384)
def variations(seq,fixed,action):
    if all(x>=50 for x in seq):
        # A segment containing only neutral words can gain at most one entity.
        n = len(seq)+1 if action=="ins" else len(seq)-len(fixed)
        return Counter({(0,0,0,0):n*(1 if action=="del" else len(REPS))})
    return Counter(masks(extract_graph(canonical_text(t))) for t in edits(seq,fixed,action))


def _ok(n,expected,obs):
    m = 10 if obs[3].bit_count()>=8 else 8 if obs[3].bit_count()<=2 else 0
    zoom = ALL if n==10 else MASK8
    return n==m and all(((g^h)&zoom).bit_count()<=2 for g,h in zip(expected,obs))


def segments(text):
    value = unicodedata.normalize("NFKC",text).casefold().replace("ё","е")
    for segment in _PART.split(value):
        words = _WORD.findall(segment)
        fixed = frozenset(i for i,w in enumerate(words) if w in PUNCT)
        yield tuple(map(encode,words)),fixed


def canonical_overview(text):
    return all(len(a)<=1 and len({j for _,_,j,_ in d})==len(d) for a,d in mentions(text))


def certify(text,episode,*,crosscheck=True):
    n = episode["animals"]
    game = RelationGame(episode["seed"])
    expected = masks(episode["graph"])
    chunks = list(segments(text))
    parts = [masks(extract_graph(canonical_text(seq))) for seq,_ in chunks]
    graph = merge(parts)
    assert graph==masks(extract_graph(text))

    def direct(x):
        read = game.decode(x)
        return read.detected and read.data==episode["data"] and read.animals==n

    clean = direct(text)
    assert clean==_ok(n,expected,graph)
    simple = (canonical_overview(text) and graph[:len(expected)]==expected
              and (n==10 or not graph[3]))
    results = dict(original=clean,structural=simple,checks=0)
    rng = np.random.default_rng([619301,episode["id"]])
    for action in ACTIONS:
        tried=failed=0
        for i,(seq,fixed) in enumerate(chunks):
            background = merge(parts[:i]+parts[i+1:])
            for graph1,c in variations(seq,fixed,action).items():
                candidate = tuple(x|y for x,y in zip(background,graph1,strict=True))
                tried += c
                if not _ok(n,expected,candidate):
                    failed += c
            if crosscheck and i%3==0:
                opts = list(edits(seq,fixed,action))
                if opts:
                    fragment = opts[int(rng.integers(len(opts)))]
                    reconstructed = ". ".join(canonical_text(fragment if k==i else s)
                                              for k,(s,_) in enumerate(chunks))
                    candidate = merge([background,masks(extract_graph(canonical_text(fragment)))])
                    assert direct(reconstructed)==_ok(n,expected,candidate)
                    results["checks"] += 1
        passed = clean and failed==0
        if simple:
            assert passed
        results[action] = dict(tried=tried,failed=failed,certified=passed)
    results["all"] = all(results[a]["certified"] for a in ACTIONS)
    return results


def run():
    assert [encode(rep) for rep in REPS]==list(range(52))
    source = cases()
    data = {"source":{ep["id"]:ep["text"] for ep in source}}
    for lang in ("ru","de"):
        digest,items = check_rows(HERE/f"mt_{lang}.jsonl")
        assert digest==json.loads((HERE/f"mt_{lang}_run.json").read_text())["sha256"]
        data["mt_"+lang] = {i:x["text"] for i,x in items.items()}
    digest,items = check_rows(HERE/"outputs.jsonl")
    assert digest==json.loads((HERE/"gpu_evaluation.json").read_text())["digests"]["output"]
    for j,key in enumerate(PROMPTS):
        data["gpu_"+key] = {i:x["text"] for k,x in items.items()
                            for i,r in [divmod(k,len(PROMPTS))] if r==j}
    output = {}
    for kind,docs in data.items():
        started = time.process_time()
        selected = {}
        for n in (8,10):
            records = {ep["id"]:certify(docs[ep["id"]],ep) for ep in source if ep["animals"]==n}
            totals = {k:sum(r[k] for r in records.values()) for k in ("original","structural","all","checks")}
            for a in ACTIONS:
                totals[a] = sum(r[a]["certified"] for r in records.values())
                totals[a+"_count"] = sum(r[a]["tried"] for r in records.values())
            selected[n] = dict(summary=totals,results=records)
            print(kind,n,totals,round(time.process_time()-started,2),flush=True)
        output[kind] = selected
    (HERE/"word_check.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    run()
