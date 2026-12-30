"""Measure dictionary-independent UD witnesses for the editor's frozen lexical graph."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import os
from pathlib import Path
import resource
import time
from hashlib import sha256

from research.meaning_linearize.train import TRAIN, trees
from wassermark.meaning_editor import _LOCKED
from wassermark.meaning_syntax import _load, _TOKEN
from .government import children
from .morph import norm
from .pilot import RU, attrs
from .data import documents, dump

GRAPH = "a4ffa361ded38379b55b2e8f108817fe3291169000f635bbadb1a8c401e95972"
POS = {"ADJ","ADV","NOUN","VERB"}
REL = {"obj","iobj","nsubj","nsubj:pass","amod","advmod","nmod","obl","acl","xcomp","advcl"}


def targets(tree,deps):
    return {i for i,n in enumerate(tree)
            if (n.pos in POS and not n.named and (not i or n.word.islower()) and RU.fullmatch(n.word)
                and not (i and tree[i-1].pos=="NUM")
                and not (i+1<len(tree) and tree[i+1].pos=="NUM")
                and not any(tree[j].pos in ("NUM","PROPN") for j in deps[i]))}


def links(tree,deps,valid):
    for i in valid:
        n = tree[i]
        if n.head not in valid or n.rel not in REL:
            continue
        top = tree[n.head]
        markers = tuple(norm(tree[j].lemma) for j in deps[i] if tree[j].rel=="case")
        case = attrs(n.feats).get("Case","") if n.pos=="NOUN" else ""
        yield n.head,i,(top.pos,norm(top.lemma),n.rel,n.pos,norm(n.lemma),case,markers)


def context(tree,deps,valid):
    found = defaultdict(list)
    for h,d,key in links(tree,deps,valid):
        found[h].append((key,1))
        found[d].append((key,4))
    return found


def support(directory, requests):
    counts = {key:0 for key in requests}
    for stem in TRAIN:
        for tree in trees(directory, stem):
            deps = children(tree)
            for _,_,key in links(tree,deps,targets(tree,deps)):
                if key in counts:
                    counts[key] += 1
    return counts


def mine(docs,parser,path):
    from wassermark.meaning_models import Graph
    if sha256(path.read_bytes()).hexdigest()!=GRAPH:
        raise ValueError(f"Unknown graph: {path}")
    graph = Graph(path)
    totals = Counter()
    proposals = []
    queries = set()
    for doc in docs:
        locks = [m.span() for m in _LOCKED.finditer(doc.text)]
        for idx,(offset,source) in enumerate(doc.units):
            if source.startswith(("—", "–", "-")):
                continue
            spans = tuple(_TOKEN.finditer(source))
            mapping = {s.span():i for i,s in enumerate(spans)}
            tree = parser.parse(tuple(s.group() for s in spans))
            deps = children(tree)
            valid = targets(tree,deps)
            ctx = context(tree,deps,valid)
            for edit,meta in graph.edits(source):
                totals["raw"] += 1
                i = mapping.get((edit.start,edit.end))
                if (i not in valid or any(lo<offset+edit.end and offset+edit.start<hi for lo,hi in locks)
                        or not RU.fullmatch(edit.text)):
                    continue
                old = norm(tree[i].lemma)
                if old not in (meta["a"],meta["b"]):
                    continue
                new = meta["b"] if old==meta["a"] else meta["a"]
                totals["eligible"] += 1
                if not ctx[i]:
                    continue
                totals["linked"] += 1
                pairs = []
                for key,slot in ctx[i]:
                    alt = (*key[:slot],new,*key[slot+1:])
                    queries.update((key,alt))
                    pairs.append((key,alt))
                sound = replace(edit,start=offset+edit.start,end=offset+edit.end,kind="linked-lex")
                proposals.append((doc.name,idx,tree,i,sound,pairs,meta,new))
    graph.parse.cache_clear()
    return proposals,queries,totals


def validate(tree,other,i,new):
    if not other or len(other)!=len(tree):
        return False,False
    def equal(j):
        a,b = tree[j],other[j]
        lemma = new if j==i else norm(a.lemma)
        return ((a.pos,a.head,a.rel,a.feats,lemma)==(b.pos,b.head,b.rel,b.feats,norm(b.lemma)))
    return equal(i),all(equal(j) for j,node in enumerate(tree) if node.pos!="PUNCT")


def pilot(directory,graph,paths,output):
    p = _load("ru",Path(os.environ["WASSERMARK_UDPIPE"]))
    start = time.process_time()
    proposals,queries,counts = mine(documents(paths),p,graph)
    print("base",len(queries),counts,round(time.process_time()-start,3),flush=True)
    stats = support(directory,queries)
    rows, seen = [], set()
    for name,idx,tree,i,edit,pairs,meta,new in proposals:
        hits = [(stats[x],stats[y]) for x,y in pairs]
        novel = sum(y>0 for x,y in hits)
        double = sum(min(x,y)>0 for x,y in hits)
        if not novel:
            continue
        uid = f"{name}/{idx}/{i}/{edit.text}"
        if uid in seen:
            continue
        seen.add(uid)
        words = [n.word for n in tree]
        words[i] = edit.text
        other = p.parse(tuple(words))
        matched,stable = validate(tree,other,i,new)
        counts["support"] += 1
        counts["both"] += int(bool(double))
        counts["matched"] += int(matched)
        counts["stable"] += int(stable)
        rows.append(dict(uid=uid,doc=name,sentence=idx,token=i,edit=asdict(edit),pos=tree[i].pos,
                         hits=hits,novel=novel,double=double,shared=meta["shared"]+meta["syn"],
                         high=meta["high"],quality=meta["q"],matched=matched,stable=stable))
    print(counts,len(rows),round(time.process_time()-start,3),
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump(output,dict(counts=dict(counts),records=rows))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train",type=Path)
    cli.add_argument("graph",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("inputs",nargs="+",type=Path)
    opt = cli.parse_args()
    pilot(opt.train,opt.graph,opt.inputs,opt.output)
