"""Look for a text-local full noun realizing a non-subject third-person pronoun."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import resource
import time

from wassermark.meaning_constructions import _change_case
from wassermark.meaning_editor import _LOCKED, local_edit
from wassermark.meaning_syntax import _load, _TOKEN
from .government import children
from .morph import norm
from .pilot import RU, CASE, GENDER, NUMBER, attrs, morph
from .data import documents, dump

SUBJECTS = {"nsubj","nsubj:pass"}
OBJECTS = {"obj","iobj","obl","nmod"}


@dataclass(frozen=True)
class Antecedent:
    node: object
    sent: int
    position: int
    index: int
    admitted: bool


def signatures(n, case):
    result = set()
    for p in morph().parse(n.word):
        if p.tag.POS!="NPRO" or "3per" not in p.tag or p.tag.case!=CASE[case]:
            continue
        result.add((p.tag.number,None if p.tag.number=="plur" else p.tag.gender))
    return result


def same_class(n, allowed):
    f = attrs(n.feats)
    num = NUMBER.get(f.get("Number"))
    kind = GENDER.get(f.get("Gender"))
    return (num,None if num=="plur" else kind) in allowed


def candidates(prior, target, sent, position, allowed):
    matches = []
    for x in reversed(prior):
        if sent-x.sent>3 or position-x.position>60:
            break
        if not same_class(x.node,allowed):
            continue
        if x.sent==sent and (x.node.rel in SUBJECTS and x.node.head==target.head
                             or x.index==target.head):
            continue
        matches.append(x)
    return matches


def validate(tree,other,i,antecedent,poss):
    if len(tree)!=len(other):
        return False,False
    def point(j):
        if poss and j in (i,i+1):
            return 2*i+1-j
        return j
    n = tree[i]
    p = other[point(i)]
    case = "Gen" if poss else attrs(n.feats).get("Case")
    if (p.pos!="NOUN" or norm(p.lemma)!=norm(antecedent.lemma)
            or p.rel!=("nmod" if poss else n.rel)
            or p.head!=point(n.head) or attrs(p.feats).get("Case")!=case
            or attrs(p.feats).get("Number")!=attrs(antecedent.feats).get("Number")):
        return False,False
    for j,node in enumerate(tree):
        if j==i or node.pos=="PUNCT":
            continue
        b = other[point(j)]
        if (node.lemma,node.pos,node.rel,point(node.head),node.feats)!=(b.lemma,b.pos,b.rel,b.head,b.feats):
            return True,False
    return True,True


def scan(doc,parser):
    locks = [m.span() for m in _LOCKED.finditer(doc.text)]
    prior = []
    position = 0
    res, counts = [], Counter()
    for sent,(offset,source) in enumerate(doc.units):
        spans = tuple(_TOKEN.finditer(source))
        tree = parser.parse(tuple(s.group() for s in spans))
        deps = children(tree)
        def locked(j):
            a,b = spans[j].span()
            return any(lo<offset+b and offset+a<hi for lo,hi in locks)
        for i,n in enumerate(tree):
            position += n.pos!="PUNCT"
            if n.pos in ("NOUN","PROPN"):
                admitted = (n.pos=="NOUN" and not n.named and not locked(i) and RU.fullmatch(n.word)
                            and (not i or n.word.islower()) and not n.word.isupper()
                            and not any(tree[j].pos in ("NUM","PROPN") for j in deps[i]))
                prior.append(Antecedent(n,sent,position,i,bool(admitted)))
                continue
            if (n.pos not in ("DET","PRON") or locked(i) or source.startswith(("—", "–", "-"))
                    or any(tree[j].rel not in ("case","punct") for j in deps[i])):
                continue
            poss = (n.rel=="det" and n.head==i+1 and tree[n.head].pos=="NOUN"
                    and tree[n.head].word.islower() and not locked(n.head)
                    and not any(j>n.head and tree[j].rel in ("nmod","appos","flat") for j in deps[n.head]))
            if not poss and n.rel not in OBJECTS:
                continue
            case = "Gen" if poss else attrs(n.feats).get("Case")
            if case not in CASE or case=="Nom":
                continue
            allowed = signatures(n,case)
            if not allowed:
                continue
            counts["pronouns"] += 1
            near = candidates(prior,n,sent,position,allowed)
            if not near:
                continue
            counts["has_previous"] += 1
            unique = len({norm(x.node.lemma) for x in near})==1
            choices = []
            for match in near:
                if not match.admitted:
                    continue
                if not choices or match.node.rel in SUBJECTS:
                    choices.append(match)
                if match.node.rel in SUBJECTS:
                    break
            outputs = set()
            for item in choices:
                form = _change_case(item.node,CASE[case])
                if not form or form.lower() in outputs:
                    continue
                outputs.add(form.lower())
                value = form.lower()
                if poss:
                    value = tree[n.head].word+" "+value
                if not i and n.word[:1].isupper():
                    value = value[:1].upper()+value[1:]
                end = i+int(poss)
                alt = source[:spans[i].start()] + value + source[spans[end].end():]
                label = "possessive" if poss else "oblique"
                edit = local_edit(source,alt,offset,label,2.4)
                if not edit:
                    continue
                other = parser.parse(tuple(_TOKEN.findall(alt)))
                matched, stable = validate(tree,other,i,item.node,poss)
                counts[label] += 1
                counts["matched"] += int(matched)
                counts["stable"] += int(stable)
                uid = f"{doc.name}/{sent}/{i}/{item.sent}/{item.index}"
                res.append(dict(uid=uid,doc=doc.name,sentence=sent,token=i,edit=asdict(edit),prior=item.sent,
                                gap=sent-item.sent,nearest=item==near[0],distance=position-item.position,
                                unique=unique,prior_subject=item.node.rel in SUBJECTS,matched=matched,stable=stable))
    return counts,res


def pilot(paths, output):
    p = _load("ru",Path(os.environ["WASSERMARK_UDPIPE"]))
    start = time.process_time()
    counts, records = Counter(), []
    for doc in documents(paths):
        stats, rows = scan(doc,p)
        counts.update(stats)
        records.extend(rows)
    print(counts,len(records),round(time.process_time()-start,3),
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dump(output,dict(counts=dict(counts),records=records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("inputs",type=Path,nargs="+")
    opt = cli.parse_args()
    pilot(opt.inputs,opt.output)
