"""S24-T. Matched code capacity and separate blind transmission through one pivot."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import math
import time

from wassermark.sentence_payload import segments
from wassermark.wordcode import words
from .channel import Reader
from .drafts import HERE,load,dump,render
from .evaluate import SEEDS,validate
from .external import key,payload
from .judge import BIT
from .search import Half,solve,partition,LIMIT
from .translation import matching,capacity
from .t_audit import approved,positions
from .t_mt import entries


@dataclass(frozen=True)
class Variant:
    uid: int
    body: str
    safe: bool
    cost: int
    en: str
    de: str
    ru: str

    def text(self,lang):
        return getattr(self,lang)

    def form(self,lang):
        return tuple(words(self.text(lang)))


def grids(docs):
    expected = entries()
    rows = load(HERE/"t_batch.json")["items"]
    if len(expected)!=len(rows) or any(r[k]!=v for r,e in zip(rows,expected,strict=True) for k,v in e.items()):
        raise ArithmeticError("changed translation input order")
    reviews = load(HERE/"t_reviews.json")["rows"]
    grid = defaultdict(list)
    j = 0
    for (doc,i,original,options),grade in zip(positions(docs),reviews,strict=True):
        if (doc,i)!=(grade["id"],grade["slot"]) or grade["samples"]!=[o["sample"] for o in options]:
            raise ArithmeticError("source slot order changed")
        choices = []
        for mask,a in zip("1"+grade["pass_mask"],[original]+options,strict=True):
            r = rows[j]
            cost = 0 if r["j"]==0 else 15+math.ceil(20*(1-a["entail"]))
            choices.append(Variant(j,a["body"],mask=="1",cost,r["en"],r["de"]["text"],r["ru"]["text"]))
            j += 1
        assert choices[0].cost==0 and choices[0].safe
        grid[doc].append(choices)
    assert j==len(rows)
    return grid


def describe(choices):
    counts = {lang:[] for lang in ("en","de","ru","paired","collapse")}
    selection = []
    for group in choices:
        for lang in ("en","de","ru"):
            counts[lang].append(len({v.form(lang) for v in group}))
        edges = [(v.form("de"),v.form("ru")) for v in group]
        matched = matching(edges)
        selection.append([group[i].uid for i in matched])
        counts["paired"].append(len(matched))
        counts["collapse"].append(edges.count(edges[0]))
    result = {lang:capacity(counts[lang]) for lang in ("en","de","ru","paired")}
    result.update(both_as_source=counts["collapse"],selected=selection)
    return result


def setup(r,choices,lang):
    n = len(choices)
    if not r.active(n):
        return None
    groups = []
    for j,(opts,table) in enumerate(zip(choices,r.tables(n),strict=True)):
        representatives = {}
        for v in sorted(opts,key=lambda x:x.cost):
            seq = segments(v.text(lang))
            if len(seq)!=1:
                if not v.cost:
                    return None
                continue
            z = r.symbol(j,seq[0])
            representatives.setdefault(table[z],v)
        groups.append(list(representatives.items()))
    parts,count = partition(groups,LIMIT)
    groups = [g[:m] for g,m in zip(groups,count,strict=True)]
    return groups,[Half(side,groups) for side in parts]


def reconstruct(r,prepared,number,b):
    if prepared is None:
        return None
    groups,halves = prepared
    n = len(groups)
    if b not in r.active(n):
        return None
    match = solve(*halves,*r.center(n,number,b))
    if match is None:
        return None
    ind = [0]*n
    for half,idx in zip(halves,match[:2],strict=True):
        half.indices_for(idx,ind)
    return [g[i][1] for g,i in zip(groups,ind,strict=True)]


def matched(r,text,b,number):
    hit = r.decode(text)
    return hit.detected and hit.bits==b and hit.value==number


def trial(doc,r,prepared,lang,seed,safe):
    for b in BIT:
        number = payload(doc["index"],b)
        row = dict(id=doc["id"],lang=lang,seed=seed,safe=safe,b=b,v=number,
                   success=False,status="no_match")
        picked = reconstruct(r,prepared,number,b)
        if picked:
            text = render(doc,[v.body for v in picked])
            forms = {l:" ".join(v.text(l) for v in picked) for l in ("de","ru")}
            forms["en"] = text
            row.update(choice=[v.uid for v in picked],
                       cost=sum(v.cost for v in picked),words=sum(v.cost>0 for v in picked))
            source = forms[lang]
            if tuple(map(tuple,segments(source)))!=tuple(v.form(lang) for v in picked):
                row.update(status="boundaries")
            else:
                if not matched(r,source,b,number):
                    raise ArithmeticError("direct text check failed")
                row.update(success=True,status="transmitted",
                           substitutions=validate(r,source,b,number))
                if lang=="en":
                    for l in ("de","ru"):
                        row["read_"+l] = matched(r,forms[l],b,number)
        yield row


def run():
    start = time.process_time()
    docs = approved()
    g = grids(docs)
    info,report,used = [],[],set()
    for doc in docs:
        for safe in (True,False):
            opts = [[v for v in group if v.safe or not safe] for group in g[doc["id"]]]
            used.update(group[0].uid for group in opts)
            sizes = describe(opts)
            info.append(dict(id=doc["id"],safe=safe,**sizes))
            print(doc["id"],safe,*[round(sizes[k]["mean"],6) for k in ("en","de","ru","paired")])
            for seed in SEEDS:
                r = Reader(key(seed))
                for lang in ("en","de","ru"):
                    prepared = setup(r,opts,lang)
                    report.extend(trial(doc,r,prepared,lang,seed,safe))
    for row in report:
        if row["success"]:
            used.update(row["choice"])
    assert len(report)==3*2*3*3*4
    for safe in (True,False):
        for lang in ("en","de","ru"):
            group = [r for r in report if r["safe"]==safe and r["lang"]==lang]
            print(safe,lang,[sum(r["success"] for r in group if r["b"]==b) for b in BIT])
    dump(HERE/"t_tech.json",dict(rows=report,used=sorted(used),counts=info,
                                  cpu=time.process_time()-start))


def collision_table(batch):
    """Descriptive check, outside the transmission gate, with one label per edit."""
    results = []
    pos = 0
    for grade in load(HERE/"t_reviews.json")["rows"]:
        source = batch[pos]
        pos += 1
        for flag in grade["pass_mask"]:
            row = batch[pos]
            assert row["doc"]==grade["id"] and row["i"]==grade["slot"]
            same = {lg:words(source[lg]["text"])==words(row[lg]["text"]) for lg in ("de","ru")}
            results.append(dict(uid=pos,id=grade["id"],pass_review=flag=="1",**same))
            pos += 1
    assert pos==len(batch)
    return results


def replicate():
    batch = load(HERE/"t_batch.json")["items"]
    replay = {v["uid"]:v for v in load(HERE/"t_repeat.json")["items"]}
    tech = load(HERE/"t_tech.json")
    if set(tech["used"])!=set(replay):
        raise ArithmeticError("repeat set differs")
    output = dict(changed={},results=[],overlap=collision_table(batch))
    for l in ("de","ru"):
        change = sum(words(batch[j][l]["text"])!=words(rep[l]["text"]) for j,rep in replay.items())
        output["changed"][l] = dict(n=len(replay),changed=change)
    for i,r in enumerate(tech["rows"]):
        if not r["success"] or r["lang"]=="en":
            continue
        selected = [replay[j] for j in r["choice"]]
        text = " ".join(v[r["lang"]]["text"] for v in selected)
        reader = Reader(key(r["seed"]))
        ok = matched(reader,text,r["b"],r["v"])
        output["results"].append(dict(index=i,success=ok))
    print(output["changed"],"replayed",sum(r["success"] for r in output["results"]),
          len(output["results"]))
    dump(HERE/"t_recheck.json",output)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeat",action="store_true")
    args = p.parse_args()
    (replicate if args.repeat else run)()
