"""Paradigm alternatives with the same core features, measured on S122 inputs."""
import argparse
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
import os
from pathlib import Path
import resource
import time

from research.meaning_linearize.train import TRAIN, trees
from wassermark.meaning_editor import _LOCKED, local_edit
from wassermark.meaning_syntax import _load, _TOKEN
from .data import documents, dump
from .pilot import RU, CASE, GENDER, NUMBER, attrs, morph

POS = dict(NOUN={"NOUN"}, ADJ={"ADJF","ADJS","COMP","PRTF","PRTS"},
           PRON={"NPRO","ADJF"}, DET={"NPRO","ADJF"}, ADP={"PREP"}, VERB={"VERB","INFN","PRTF","PRTS","GRND"},
           AUX={"VERB","INFN"}, ADV={"ADVB","COMP"}, SCONJ={"CONJ"}, CCONJ={"CONJ"}, PART={"PRCL"})
VARY = frozenset("V-oy V-ej V-ey V-en V-ie V-sh Vpre".split())
BAN = frozenset("Arch Infr Slng Erro Dist Abbr Name Surn Geox Orgn Patr Init V-be V-bi Trad".split())
LONG = frozenset("ADJS ADJF nomn ablt".split())


def norm(s):
    return s.casefold().replace("ё","е")


def signed(s, w):
    return w.capitalize() if s[0].isupper() else w


def fits(node, p):
    if (p.tag.POS not in POS.get(node.pos,()) or not p.is_known
            or p.tag.grammemes & BAN):
        return False
    f = attrs(node.feats)
    if node.pos == "ADP":
        return True
    if norm(node.lemma) != norm(p.normal_form):
        return False
    for cat, tags, value in (("Number",NUMBER,p.tag.number), ("Gender",GENDER,p.tag.gender),
                             ("Case",CASE,p.tag.case)):
        if cat in f and value and tags.get(f[cat]) != value:
            return False
    return True


@lru_cache(maxsize=6000)
def forms(node, pred):
    if node.pos not in POS:
        return ()
    seen = set()
    for p in morph().parse(node.word):
        if not fits(node,p):
            continue
        base = p.tag.grammemes - VARY
        for q in p.lexeme:
            if (not q.is_known or q.tag.grammemes & BAN or not RU.fullmatch(q.word)
                    or norm(q.word) == norm(node.word)):
                continue
            main = q.tag.grammemes - VARY
            if main == base:
                tags = (q.tag.grammemes | p.tag.grammemes) & VARY
                label = "preposition" if node.pos == "ADP" else "-".join(sorted(tags)) or "equal"
            elif (pred and {p.tag.POS,q.tag.POS} == {"ADJS","ADJF"}
                  and main-LONG == base-LONG and not q.tag.grammemes & VARY):
                label = "predicate"
            else:
                continue
            seen.add((label,signed(node.word,q.word)))
    return tuple(sorted(seen))


def annotated(docs, parser):
    parsed = {}
    counts = Counter()
    rows = []
    for doc in docs:
        locks = [m.span() for m in _LOCKED.finditer(doc.text)]
        for idx,(offset,source) in enumerate(doc.units):
            spans = tuple(_TOKEN.finditer(source))
            tree = parser.parse(tuple(s.group() for s in spans))
            parsed[doc.name,idx] = tree
            for i,node in enumerate(tree):
                a,b = spans[i].span()
                if (not RU.fullmatch(node.word) or node.word.isupper() and len(node.word)>1
                    or node.named or i and not node.word.islower()
                    or source.startswith(("—", "–", "-"))
                    or any(lo<offset+b and offset+a<hi for lo,hi in locks)):
                    continue
                pred = node.pos == "ADJ" and any(n.head==i and n.rel=="nsubj" for n in tree)
                for label,alt in forms(node,pred):
                    if label=="preposition" and (i+1>=len(tree) or not RU.fullmatch(tree[i+1].word)):
                        continue
                    target = source[:a]+alt+source[b:]
                    edit = local_edit(source,target,offset,"paradigm-"+label,1.8)
                    if edit is None:
                        continue
                    counts[label] += 1
                    tail = norm(tree[i+1].word) if label=="preposition" else ""
                    rows.append(dict(doc=doc.name, sentence=idx, token=i,
                                     uid=f"{doc.name}/{idx}/{i}/{label}/{alt}", edit=asdict(edit), label=label,
                                     old=(node.pos,norm(node.word),tail), new=(node.pos,norm(alt),tail)))
    forms.cache_clear()
    return rows, parsed, counts


def observe(directory, rows):
    counts = {r[tag]:0 for r in rows for tag in ("old","new")}
    for stem in TRAIN:
        for tree in trees(directory, stem):
            for i,node in enumerate(tree):
                if node.pos=="ADP":
                    if i+1==len(tree):
                        continue
                    key = (node.pos,norm(node.word),norm(tree[i+1].word))
                else:
                    key = (node.pos,norm(node.word),"")
                if key in counts:
                    counts[key] += 1
    return counts


def stable(tree, other, i, pred):
    if len(tree) != len(other):
        return False
    for j,(a,b) in enumerate(zip(tree,other,strict=True)):
        if a.pos=="PUNCT" and b.pos=="PUNCT":
            continue
        if (a.pos,a.head,a.rel,a.lemma)!=(b.pos,b.head,b.rel,b.lemma):
            return False
        fa,fb = dict(attrs(a.feats)),dict(attrs(b.feats))
        if pred and j==i:
            for k in ("Case","Variant"):
                fa.pop(k,None)
                fb.pop(k,None)
        if fa != fb:
            return False
    return True


def pilot(directory, paths, output):
    start = time.process_time()
    p = _load("ru",Path(os.environ["WASSERMARK_UDPIPE"]))
    docs = list(documents(paths))
    rows, parsed, original = annotated(docs,p)
    print("base",len(rows),original,flush=True)
    observed = observe(directory,rows)
    kept = []
    for row in rows:
        counts = [observed[row[k]] for k in ("old","new")]
        if not min(counts) and row["label"]=="preposition":
            continue
        tree = parsed[row["doc"],row["sentence"]]
        i = row["token"]
        words = [n.word for n in tree]
        words[i] = row["edit"]["text"]
        other = p.parse(tuple(words))
        row["counts"] = counts
        row["stable"] = stable(tree,other,i,row["label"]=="predicate")
        kept.append(row)
    merged = dict(raw=dict(original), total=len(rows), records=kept,
                  retained=dict(Counter(r["label"] for r in kept)))
    dump(output,merged)
    print("kept",len(kept),merged["retained"], round(time.process_time()-start,3),
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("inputs", type=Path, nargs="+")
    opt = cli.parse_args()
    pilot(opt.train,opt.inputs,opt.output)
