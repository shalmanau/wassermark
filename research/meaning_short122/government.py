"""Estimate alternate Russian case frames from lexical argument pairs in UD train."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import resource
import time

from research.meaning_linearize.train import TRAIN, trees
from wassermark.meaning_constructions import _change_case
from wassermark.meaning_editor import _LOCKED, local_edit
from wassermark.meaning_syntax import _load, _TOKEN

from .data import documents, dump
from .morph import norm
from .pilot import RU, CASE, attrs

ROLES = {"nmod","obj","iobj","obl"}
HEAD = {"NOUN","VERB","ADJ"}


@dataclass(frozen=True)
class Arc:
    index: int
    marker: int
    pos: str
    gov: str
    noun: str
    frame: tuple


def children(tree):
    dependents = defaultdict(list)
    for i, t in enumerate(tree):
        dependents[t.head].append(i)
    return dependents


def arcs(tree, deps):
    for i, t in enumerate(tree):
        if t.pos != "NOUN" or t.rel not in ROLES or t.head<0:
            continue
        top = tree[t.head]
        if top.pos not in HEAD or t.named or not RU.fullmatch(t.lemma):
            continue
        case = attrs(t.feats).get("Case")
        if case not in CASE or case=="Nom":
            continue
        ids = [j for j in deps[i] if tree[j].rel=="case"]
        if len(ids)>1:
            continue
        marker = -1
        prep = ""
        if ids:
            marker = ids[0]
            m = tree[marker]
            if (m.pos!="ADP" or marker>=i or not RU.fullmatch(m.lemma)
                    or any(tree[j].rel=="fixed" for j in deps[marker])):
                continue
            prep = norm(m.lemma)
        yield Arc(i,marker,top.pos,norm(top.lemma),norm(t.lemma),(t.rel,prep,case))


class Evidence:
    def __init__(self):
        self.pair = Counter()
        self.head = defaultdict(lambda:defaultdict(set))
        self.noun = defaultdict(lambda:defaultdict(set))
        self.surface = defaultdict(Counter)

    def update(self, a, word):
        self.pair[a.pos,a.gov,a.noun,a.frame] += 1
        self.head[a.pos,a.gov][a.frame].add(a.noun)
        self.noun[a.pos,a.noun][a.frame].add(a.gov)
        if a.marker >= 0:
            self.surface[a.frame[1]][word.casefold()] += 1

    def alternatives(self, a):
        h = self.head[a.pos,a.gov]
        d = self.noun[a.pos,a.noun]
        for frame in sorted(h.keys() & d.keys()):
            if (frame==a.frame or frame[1]==a.frame[1] and frame[1]
                    or frame[1:]==a.frame[1:]):
                continue
            direct = self.pair[a.pos,a.gov,a.noun,frame]
            x = len(h[a.frame].intersection(h[frame])-{a.noun})
            y = len(d[a.frame].intersection(d[frame])-{a.gov})
            if direct or x and y:
                base = self.pair[a.pos,a.gov,a.noun,a.frame]
                yield frame,dict(base=base,direct=direct,cross_h=x,cross_d=y)


def observe(directory, questions):
    wanted_h = {(a.pos,a.gov) for a in questions}
    wanted_d = {(a.pos,a.noun) for a in questions}
    evidence = Evidence()
    for stem in TRAIN:
        for tree in trees(directory, stem):
            for a in arcs(tree,children(tree)):
                if (a.pos,a.gov) in wanted_h or (a.pos,a.noun) in wanted_d:
                    evidence.update(a,tree[a.marker].word if a.marker >= 0 else "")
    return evidence


def span(tree, deps, a):
    """Use only the contiguous part from the marker to the inflected head."""
    i = a.index
    agree = []
    for j in deps[i]:
        if j==a.marker:
            continue
        t = tree[j]
        if t.rel in ("amod","det") and t.pos in ("ADJ","DET") and j<i and not deps[j]:
            if attrs(t.feats).get("Case")!=a.frame[2]:
                return None
            agree.append(j)
        elif t.rel not in ("nmod","punct","acl","acl:relcl") or j<i:
            return None
    ids = sorted(agree)+[i]
    if a.marker>=0:
        ids = [a.marker]+ids
    if ids != list(range(ids[0],i+1)):
        return None
    if any((tree[j].named or tree[j].word.isupper() and len(tree[j].word)>1
            or j and not tree[j].word.islower() or not RU.fullmatch(tree[j].word))
           for j in ids):
        return None
    return ids


def replace(tree, spans, source, a, ids, target, evidence):
    prefix = []
    words = []
    for j in ids:
        if j==a.marker:
            continue
        token = tree[j].word if a.frame[2]==target[2] else _change_case(tree[j],CASE[target[2]])
        if not token:
            return
        words.append(token.lower() if j==0 else token)
    if target[1]:
        freq = evidence.surface[target[1]]
        options = [w for w in freq if RU.fullmatch(w)]
        if not options:
            return
        prefix.append(max(options,key=lambda w:freq[w]))
    value = " ".join(prefix+words)
    if ids[0]==0 and tree[0].word[0].isupper():
        value = value[0].upper()+value[1:]
    return source[:spans[ids[0]].start()]+value+source[spans[ids[-1]].end():]


def check(tree, alt, a, ids, target):
    shift = int(bool(target[1]))-int(a.marker>=0)
    if len(alt) != len(tree)+shift:
        return False,False
    def point(j):
        return j+shift if j>=ids[0] else j
    new_arcs = list(arcs(alt,children(alt)))
    next_arc = next((b for b in new_arcs if b.index==point(a.index) and b.frame==target
                     and b.gov==a.gov and b.pos==a.pos and b.noun==a.noun),None)
    if not next_arc or alt[next_arc.index].head != point(tree[a.index].head):
        return False,False
    for j,node in enumerate(tree):
        if j==a.marker or node.pos=="PUNCT":
            continue
        other = alt[point(j)]
        keep = target[0] if j==a.index else node.rel
        if ((node.pos,norm(node.lemma),keep,point(node.head))
                !=(other.pos,norm(other.lemma),other.rel,other.head)):
            return True,False
        f = dict(attrs(node.feats))
        if j in ids:
            f["Case"] = target[2]
            if node.pos in ("ADJ","DET"):
                f.pop("Animacy",None)
        g = dict(attrs(other.feats))
        if j in ids and node.pos in ("ADJ","DET"):
            g.pop("Animacy",None)
        if f != g:
            return True,False
    return True,True


def pilot(directory, paths, output):
    p = _load("ru",Path(os.environ["WASSERMARK_UDPIPE"]))
    docs = list(documents(paths))
    start = time.process_time()
    sources = []
    queries = []
    for doc in docs:
        locks = [m.span() for m in _LOCKED.finditer(doc.text)]
        for idx,(offset,source) in enumerate(doc.units):
            spans = tuple(_TOKEN.finditer(source))
            tree = p.parse(tuple(s.group() for s in spans))
            deps = children(tree)
            found = list(arcs(tree,deps))
            sources.append((doc,idx,offset,source,spans,tree,deps,locks,found))
            queries.extend(found)
    print("arcs",len(queries),flush=True)
    evidence = observe(directory,queries)
    print("profiles",len(evidence.pair),round(time.process_time()-start,3),flush=True)
    counts, records = Counter(), []
    for doc,idx,offset,source,spans,tree,deps,locks,found in sources:
        seen = set()
        for a in found:
            counts["arcs"] += 1
            options = list(evidence.alternatives(a))
            if not options:
                continue
            counts["supported"] += 1
            counts["direct"] += any(score["direct"]>0 for _,score in options)
            counts["both"] += any(min(score["base"],score["direct"])>0 for _,score in options)
            counts["cross"] += any(min(score["cross_h"],score["cross_d"])>0 for _,score in options)
            counts["double"] += any(min(score["cross_h"],score["cross_d"])>=2 for _,score in options)
            ids = span(tree,deps,a)
            if not ids:
                continue
            if (any(lo<offset+spans[ids[-1]].end() and offset+spans[ids[0]].start()<hi for lo,hi in locks)
                    or source.startswith(("—", "–", "-"))):
                continue
            counts["span"] += 1
            for target,score in options:
                alt = replace(tree,spans,source,a,ids,target,evidence)
                if not alt or alt in seen:
                    continue
                edit = local_edit(source,alt,offset,"valency",2.0)
                if not edit:
                    continue
                seen.add(alt)
                counts["candidate"] += 1
                other = p.parse(tuple(_TOKEN.findall(alt)))
                matched, stable = check(tree,other,a,ids,target)
                counts["matched"] += int(matched)
                counts["stable"] += int(stable)
                uid = f"{doc.name}/{idx}/{a.index}/{'-'.join(target)}"
                records.append(dict(uid=uid,doc=doc.name,sentence=idx,token=a.index,
                                    edit=asdict(edit),original=asdict(a),target=target,
                                    matched=matched,stable=stable,profile=score))
    print(counts,len(records),round(time.process_time()-start,3),
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump(output,dict(counts=dict(counts),records=records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("inputs",type=Path,nargs="+")
    opt = cli.parse_args()
    pilot(opt.train,opt.inputs,opt.output)
