"""Explore approved combinations under repeated-word and repeated-phrase constraints."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import time

from wassermark.meaning_protocol import Found, choose, protected, read
from wassermark.meaning_style import conflict
from wassermark.meaning_text import _pieces, apply, words
from .context import all_cases
from .data import documents, dump, previous
from .measure import read as load
from .writing import additions, DET, MESSAGES

LIMIT = 40


def pairs(seq):
    return set(zip(seq,seq[1:]))


@dataclass(frozen=True)
class Effect:
    start: int
    start_conflict: bool
    fresh: frozenset
    links: frozenset
    witness: str


def effects(doc,options,rows):
    p = _pieces(doc.text)
    original = [i for i,w in enumerate(p.tokens) if DET.fullmatch(w)]
    ref = {r["proposal"]:r for r in rows}
    out = {}
    for e in options:
        a = bisect_left(p.starts,e.start)
        b = bisect_left(p.ends,e.end)+1
        before = p.tokens[a:b]
        after = words(e.text)
        if before!=words(doc.text[e.start:e.end]):
            raise ValueError("Not a full word span")
        active = frozenset(w for w in (Counter(after)-Counter(before)) if len(w)>=4)
        l = p.tokens[max(0,a-1):a]
        r = p.tokens[b:b+1]
        new = pairs(l+after+r)-pairs(l+before+r)
        witness = ""
        blocked = False
        if e in ref and ref[e]["series"]=="D":
            witness = "/".join(ref[e]["uid"].rsplit("/",2)[-2:])
            blocked = bool(new & pairs(p.tokens[max(0,a-32):a+34]))
        if e in ref and ref[e]["series"]=="A":
            blocked |= any(abs(j-a)<=12 for j in original)
        out[e] = Effect(a,blocked,active,frozenset(new),witness)
    return out


def violation(text,packet,profile):
    original = conflict(text,packet)
    if original:
        return (original,)
    det = []
    checked = []
    for e in sorted(packet.edits,key=lambda e:e.start):
        a = profile[e]
        if a.start_conflict:
            return (e,)
        if e.kind=="anaphora-det":
            if det and a.start-profile[det[-1]].start<48:
                return det[-1],e
            det.append(e)
            if len(det)>2:
                return tuple(det)
        for previous_edit in checked:
            b = profile[previous_edit]
            distance = a.start-b.start
            if ((a.witness and a.witness==b.witness)
                or distance<64 and a.fresh & b.fresh
                or distance<80 and a.links & b.links):
                return previous_edit,e
        checked.append(e)
    return ()


def lookup(text,bank,message,profile):
    stages = [lambda options:protected(text,message,options),
              lambda options:choose(text,message,options,short=False)]
    if len(message)==1:
        stages.append(lambda options:choose(text,message,options,short=True))
    trials, rejections = 0,0
    for stage in stages:
        queue = deque([frozenset()])
        seen = set(queue)
        steps = 0
        while queue and steps<LIMIT:
            steps += 1
            trials += 1
            omitted = queue.popleft()
            packet = stage([e for e in bank if e not in omitted])
            if not packet:
                continue
            bad = violation(text,packet,profile)
            if bad:
                rejections += 1
                for conflict_edit in bad:
                    updated = omitted | {conflict_edit}
                    if updated not in seen:
                        seen.add(updated)
                        queue.append(updated)
                continue
            answer = read(packet.text)
            if (not isinstance(answer,Found) or answer.message!=message or answer.corrected
                    or not packet.edits or packet.text!=apply(text,packet.edits)
                    or packet.text.count("\n")!=text.count("\n")):
                raise ValueError("Blind verification failed")
            return (answer,packet),trials,rejections
    return None,trials,rejections


def run(docs,work,output):
    bank = load(work/"style.json")
    by_doc = defaultdict(list)
    for r in all_cases(work,docs):
        by_doc[r["doc"]].append(r)
    results, examples = [], {}
    start = time.process_time()
    for key,doc in docs.items():
        current = previous(doc,bank)
        clean = [e for e in current if not e.kind.endswith(("-year-case","-year-full"))]
        extra = additions(doc,by_doc[key],"reviewed")
        edits = clean+extra
        profile = effects(doc,edits,by_doc[key])
        row = dict(doc=key,domain=doc.domain,words=doc.words,results=[],trials=0,conflicts=0)
        for msg in MESSAGES:
            pair,trials,conflicts = lookup(doc.text,edits,msg,profile)
            row["trials"] += trials
            row["conflicts"] += conflicts
            if pair:
                result,packet = pair
                digest = sha256(packet.text.encode()).hexdigest()
                row["results"].append(dict(message=msg,method=result.method,
                                           tentative=result.tentative,edits=len(packet.edits),
                                           added=sum(e in extra for e in packet.edits),digest=digest))
                examples[digest] = dict(doc=key,text=packet.text,message=msg,method=result.method,
                                        edits=[asdict(e) for e in packet.edits])
        results.append(row)
        print(key,round(time.process_time()-start,2),len(examples),row["conflicts"],flush=True)
    stats = dict(unique_texts=len(examples),attempts=len(MESSAGES)*len(docs),
                 trials=sum(r["trials"] for r in results),
                 conflicts=sum(r["conflicts"] for r in results),
                 strong=sum(not hit["tentative"] for r in results for hit in r["results"]),
                 tentative=sum(hit["tentative"] for r in results for hit in r["results"]))
    dump(work/"preferred.json",examples)
    dump(output,dict(summary=stats,docs=results))
    print(stats)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("inputs",nargs="+",type=Path)
    opt = cli.parse_args()
    run({d.name:d for d in documents(opt.inputs)},opt.work,opt.output)
