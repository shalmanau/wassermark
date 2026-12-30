"""Re-use a modifier previously attached to an identical common noun in one text."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import resource
import time

from wassermark.meaning_constructions import _change_case
from wassermark.meaning_editor import _LOCKED, local_edit
from wassermark.meaning_syntax import _load, _subtree, _TOKEN
from .government import children
from .morph import norm
from .pilot import RU, CASE, attrs, ARGUMENTS
from .data import documents, dump


@dataclass(frozen=True)
class Description:
    index: int
    sentence: int
    source_role: str
    left: bool
    nodes: tuple
    root: int

    @property
    def key(self):
        return self.left,tuple(t.lemma for t in self.nodes)


def description(tree, deps, i, sent):
    core = [j for j in deps[i] if tree[j].rel not in ("case","cc","punct")]
    if len(core)!=1:
        return
    j = core[0]
    n = tree[j]
    if (j==i-1 and n.pos=="ADJ" and n.rel=="amod" and not deps[j]
            and attrs(tree[i].feats).get("Case")==attrs(n.feats).get("Case")):
        return Description(j,sent,tree[i].rel,True,(n,),0)
    if n.pos not in ("NOUN","PROPN") or n.rel!="nmod" or "Case=Gen" not in n.feats:
        return
    ids = _subtree(tree,j)
    if (not ids or ids[0]!=i+1 or len(ids)>4
            or any(tree[k].pos not in ("NOUN","PROPN","ADJ") or
                   tree[k].rel not in ("amod","nmod","flat","flat:name") for k in ids)):
        return
    return Description(i+1,sent,tree[i].rel,False,tuple(tree[k] for k in ids),ids.index(j))


def render(node, desc, am_first):
    if not desc.left:
        return " ".join((node.word,*(n.word for n in desc.nodes)))
    case = attrs(node.feats).get("Case")
    if case not in CASE:
        return
    adj = desc.nodes[0]
    form = _change_case(adj,CASE[case])
    if not form:
        return
    if desc.index==0:
        form = form.lower()
    if am_first:
        form = form[0].upper()+form[1:]
    return form + " " + node.word.lower()


def validate(tree,other,i,desc):
    size = len(desc.nodes)
    if len(other)!=len(tree)+size:
        return False,False
    insertion = i if desc.left else i+1
    def point(j):
        return j+size if j>=insertion else j
    head = other[point(i)]
    original = tree[i]
    if ((head.lemma,head.rel,head.feats,head.head,head.pos)
            != (original.lemma,original.rel,original.feats,point(original.head),original.pos)):
        return False,False
    for j,n in enumerate(desc.nodes):
        new = other[insertion+j]
        expect = point(i) if j==desc.root else insertion+n.head-desc.index
        if ((n.lemma,n.rel,n.pos,expect)!=(new.lemma,new.rel,new.pos,new.head)):
            return False,False
        if desc.left:
            for field in ("Case","Gender","Number"):
                a,b = attrs(original.feats).get(field),attrs(new.feats).get(field)
                if (field!="Gender" or "Number=Plur" not in original.feats) and a!=b:
                    return False,False
        elif new.feats!=n.feats:
            return False,False
    for k,n in enumerate(tree):
        new = other[point(k)]
        if (n.pos!="PUNCT" and (n.lemma,n.pos,n.feats,n.rel,point(n.head))
                !=(new.lemma,new.pos,new.feats,new.rel,new.head)):
            return True,False
    return True,True


def scan(doc, parser):
    table = defaultdict(list)
    locks = [m.span() for m in _LOCKED.finditer(doc.text)]
    records, counts = [], Counter()
    for sent,(offset,source) in enumerate(doc.units):
        spans = tuple(_TOKEN.finditer(source))
        tree = parser.parse(tuple(s.group() for s in spans))
        deps = children(tree)
        def eligible(j):
            n = tree[j]
            return (RU.fullmatch(n.word) and not n.word.isupper()
                    and not any(a<offset+spans[j].end() and offset+spans[j].start()<b for a,b in locks))
        if source.startswith(("—", "–", "-")):
            continue
        for i,n in enumerate(tree):
            if (n.pos!="NOUN" or not eligible(i) or n.named or i and not n.word.islower()
                    or n.rel not in ARGUMENTS or "Number=" not in n.feats):
                continue
            key = norm(n.lemma), attrs(n.feats)["Number"]
            desc = description(tree,deps,i,sent)
            if desc and all(eligible(j) for j in range(desc.index,desc.index+len(desc.nodes))):
                table[key].append(desc)
                counts["sources"] += 1
            if (not table[key] or any(tree[j].rel not in ("case","cc","punct") for j in deps[i])
                    or i and tree[i-1].pos in ("DET","ADJ","NUM")
                    or i+1<len(tree) and tree[i+1].word in ("«","“",'"',"(")):
                continue
            counts["recipients"] += 1
            seen = set()
            known = {d.key for d in table[key]}
            for d in reversed(table[key]):
                product = render(n,d,i==0)
                if not product or product in seen:
                    continue
                seen.add(product)
                a,b = spans[i].span()
                alt = source[:a]+product+source[b:]
                name = "antecedent-adj" if d.left else "antecedent-gen"
                edit = local_edit(source,alt,offset,name,2.1)
                if not edit:
                    continue
                other = parser.parse(tuple(_TOKEN.findall(alt)))
                matched, stable = validate(tree,other,i,d)
                counts[name] += 1
                counts["matched"] += int(matched)
                counts["stable"] += int(stable)
                uid = f"{doc.name}/{sent}/{i}/{d.sentence}/{d.index}"
                records.append(dict(uid=uid,doc=doc.name,sentence=sent,token=i,edit=asdict(edit),
                                    prior=d.sentence,gap=sent-d.sentence,role=n.rel,
                                    parallel=d.source_role==n.rel,competitive=len(known)>1,
                                    attested=sum(d.key==o.key for o in table[key]),
                                    matched=matched,stable=stable))
    return counts, records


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
