"""Finite hereditary check and simultaneous editing under a word budget."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from itertools import combinations

from research.phrase_s65.patches import sentences
from wassermark.wordcode import words

from .operators import Edit, Local, free_max


MODES = ("P","U","D","R")
LIMIT = 9
WIDTH = 4


def masks(full):
    mask = full
    while True:
        yield mask
        if not mask:
            break
        mask = (mask-1) & full


def prefix_free(seqs):
    """Sorting also places any prefix conflict next to its first witness."""
    seqs = sorted(seqs)
    return bool(seqs and seqs[0] and all(a!=b[:len(a)] for a,b in zip(seqs,seqs[1:])))


def disjoint(edits):
    return not any(max(x.a,y.a)<min(x.b,y.b) for x,y in combinations(edits,2))


@dataclass
class Choice:
    penalty: int
    cost: int
    mask: int
    ops: tuple[Edit,...]
    row: list

    @property
    def slots(self):
        return len(self.ops)


def density(options):
    return {
        "intervals":len({(p.a,p.b) for p in options}), "proposals":len(options),
        "disjoint":len(free_max(options)),"by_family":dict(Counter(p.family for p in options)),
    }


def diversity(options):
    """Preserve different spans before second surface versions of the same span."""
    out,extra = [],[]
    seen = set()
    for p in options:
        span = p.a,p.b
        (extra if span in seen else out).append(p)
        seen.add(span)
    return (out+extra)[:LIMIT]


def sentence(local,mode):
    if mode not in MODES:
        raise ValueError(mode)

    def test(group):
        if mode=="P":
            return local.corroborated(group)
        return local.test(group,single=mode!="D",soft=mode=="R")

    rejected,failed = Counter(),Counter()
    approved = {}
    for p in local.options:
        if mode!="R" and not p.safe:
            rejected["unlicensed"]+=1
            continue
        bad,v = test([p])
        if bad:
            rejected[bad]+=1
            continue
        if not prefix_free([local.base.seq,v.version.seq]):
            rejected["prefix"]+=1
            continue
        approved[p] = v.version
    candidates = diversity(approved)
    versions = {0:local.base}
    costs = {0:0}
    best = {(0,0):Choice(0,0,0,(),[local.base])}
    histogram = Counter()
    seen = Counter()
    for count in range(1,min(len(candidates),WIDTH)+1):
        for selected in combinations(range(len(candidates)),count):
            edits = tuple(candidates[j] for j in selected)
            mask = sum(1<<j for j in selected)
            if not disjoint(edits):
                continue
            seen[count]+=1
            parents = [mask^(1<<j) for j in selected]
            if any(parent not in versions for parent in parents):
                failed["subset"]+=1
                continue
            if count==1:
                variant = approved[edits[0]]
            else:
                bad,v = test(edits)
                if bad:
                    failed[bad]+=1
                    continue
                variant = v.version
            variant = replace(variant,changes=tuple((j,0) for j in selected))
            row = [versions[m] for m in masks(mask) if m!=mask]+[variant]
            if not prefix_free([v.seq for v in row]):
                failed["prefix"]+=1
                continue
            versions[mask] = variant
            cost = costs[mask] = max(variant.edits,*(costs[m] for m in parents))
            histogram[count]+=1
            penalty = sum(p.penalty for p in edits)
            tag = (count,cost)
            if tag not in best or (penalty,mask)<(best[tag].penalty,best[tag].mask):
                row.sort(key=lambda v:(v.edits,len(v.changes),v.changes))
                best[tag] = Choice(penalty,cost,mask,edits,row)
    data = {"singles":density(approved), "rejected":dict(rejected),
            "tried":density(candidates),"independent":max(t[0] for t in best),
            "disjoint_subsets":dict(seen),"passing_subsets":dict(histogram),
            "rejected_subsets":dict(failed)}
    # The writer can use a union of different cubes even when no
    # individual root set of edits can have all of them simultaneously.
    union = []
    for v in sorted(versions.values(),key=lambda x:(x.edits,len(x.changes),x.changes)):
        if prefix_free([w.seq for w in union]+[v.seq]):
            union.append(v)
    data["distinct_union"] = len(union)
    data["removed_union"] = len(versions)-len(union)
    return list(best.values()),data,union


def choose(options,budget):
    """Number of places first. At equal count prefer low penalty, then low cost."""
    dp = {0:(0,0,())}
    for alternatives in options:
        nxt = {}
        for d,(size,penalty,path) in dp.items():
            for j,opt in enumerate(alternatives):
                cost = d+opt.cost
                if cost>budget:
                    continue
                tag = size-opt.slots,penalty+opt.penalty,path+(j,)
                if cost not in nxt or tag<nxt[cost]:
                    nxt[cost]=tag
        dp = nxt
    path = min((n,p,d,x) for d,(n,p,x) in dp.items())[3]
    return [opts[j] for opts,j in zip(options,path,strict=True)]


def pad(row,text):
    if not text.strip():
        raise ValueError("empty sentence")
    blank = text[:len(text)-len(text.lstrip())]
    trail = text[len(text.rstrip()):]
    return [replace(v,text=blank+v.text+trail) for v in row]


def cube(locals_,parts,budget,mode):
    packs = [sentence(local,mode) for local in locals_]
    best = choose([options for options,data,_ in packs],budget)
    rows = [pad(opt.row,s) for opt,s in zip(best,parts,strict=True)]
    assert "".join(r[0].text for r in rows)=="".join(parts)
    record = [data for options,data,_ in packs]
    lengths = [x.slots for x in best]
    details = []
    for i,(local,choice,row) in enumerate(zip(locals_,best,rows,strict=True)):
        assert len(row)==1<<choice.slots and prefix_free([v.seq for v in row])
        assert all(tuple(words(v.text))==v.seq for v in row)
        for p in choice.ops:
            src = local.text[local.tokens[p.a].start():local.tokens[p.b-1].end()]
            details.append([i,p.a,p.b,p.family,src,p.form])
    top = [next(v for v in row if len(v.changes)==k)
           for row,k in zip(rows,lengths,strict=True)]
    whole = "".join(v.text for v in top)
    assert words(whole)==[w for v in top for w in v.seq]
    log = {"sentences":record,"interventions":details,"lengths":lengths,
           "stress":whole,"stress_changes":sum(v.edits for v in top),
           "worst":sum(x.cost for x in best),"slots":sum(lengths)}
    return rows,log,[pad(u,s) for (_,_,u),s in zip(packs,parts,strict=True)]


def document(resources,text,rules):
    parts = sentences(text)
    locals_ = [Local(resources,s.strip(),rules) for s in parts]
    initial = [{"parsed":local.allowed,"raw":density(local.options),
                "licensed":density([p for p in local.options if p.safe])} for local in locals_]
    return parts,locals_,initial
