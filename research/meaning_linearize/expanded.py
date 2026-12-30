"""Exploratory S116 additions. Not part of the narrow initial-adjunct rule."""
from collections import Counter
from dataclasses import replace
from math import log
import os
from pathlib import Path
import re

from wassermark.meaning_editor import local_edit
from wassermark.meaning_linearize import (
    _Draft, _FOCUS, _Result, _SCOPE, _TOKEN, _Unit, _agreement, _arrangements, _complex,
    _contextual, _distance, _feat, _head, _islands, _load, _load_profile, _preference,
    _prepare, _rel, _safe_cut, _spell, _topology, _windows, SyntaxEdit,
)


def _packed(tree, row):
    """Keep contiguous preverbal adverbs together with a passive or active predicate."""
    at = next((i for i,g in enumerate(row) if g.role == "H"), -1)
    if at < 1:
        return
    j = at
    adv = False
    while j > 0 and row[j-1].role in ("aux", "cop", "advmod"):
        g = row[j-1]
        if g.role == "advmod":
            if g.size > 2 or tree[g.root].pos != "ADV":
                break
            adv = True
        j -= 1
    if adv:
        h = row[at].root
        unit = _Unit(h, row[j].start, row[at].stop, "H", "H", "H")
        yield row[:j]+(unit,)+row[at+1:]


def _micro(tables, tree, fan, spans, locked):
    """Move a single manner adverb in an auxiliary + participle construction."""
    base = tuple(range(len(tree)))
    for h, row in _windows(tree, fan, spans):
        if h in locked or tree[h].pos != "VERB" or "VerbForm=Part" not in tree[h].feats:
            continue
        kinds = _head(tree[h])
        for offset in range(len(row)-2):
            three = row[offset:offset+3]
            roles = [g.role for g in three]
            if roles in (["aux", "advmod", "H"], ["advmod", "aux", "H"]):
                a, b = three[:2]
            elif roles == ["aux", "H", "advmod"]:
                a, b = three[1:]
            else:
                continue
            if (a.size != 1 or b.size != 1 or not _safe_cut(tree, a.start)
                    or any(i in locked for i in range(a.start,b.stop))):
                continue
            adv = a if a.role == "advmod" else b
            n = tree[adv.root]
            if (n.pos != "ADV" or "Polarity=Neg" in n.feats
                    or _FOCUS.fullmatch(n.word) or _SCOPE.fullmatch(n.word) or fan[adv.root]):
                continue
            rank = _preference(tables,kinds,a,b)
            if not rank:
                continue
            support, p = rank
            order = base[:a.start]+(b.root,a.root)+base[b.stop:]
            summary = dict(roles=roles, moved="advmod", head=kinds[1], relation=tree[h].rel,
                           distance=1, support=support, probability=round(p,5),
                           logit=round(log(p/(1-p)),5), context=0., length=_distance(tree,order),
                           late=False, early=False, span=2)
            yield _Draft(order, "micro", round(1.75-.25*summary["logit"],4),summary)


def _scope(tree, order, lo):
    edges = set(zip(order, order[1:]))
    for j in range(1,len(tree)):
        if (j-1,j) in edges or _safe_cut(tree, j):
            continue
        if j == lo and (tree[j-1].pos == "SCONJ" or tree[j-1].word.lower().startswith("котор")):
            continue
        return False
    return True


def _extra(tables, tree, fan, spans, locked):
    """Use one added projection for the predicate. Keep adverbial scopes fixed."""
    original = tuple(range(len(tree)))
    # Ignore lexical ambiguity of a numeral inside an intact subject, retaining
    # every token and tag. Its phrase is subject to the same repeated analysis.
    proxy = tuple(replace(n,lemma="") if n.pos=="NUM" and _rel(n)=="nummod" else n for n in tree)
    for h, row in _windows(tree,fan,spans):
        if h in locked or tree[h].pos not in ("VERB", "AUX", "ADJ", "ADV", "NOUN"):
            continue
        kinds = _head(tree[h])
        views = [_complex(tree,row), *_packed(tree,row)]
        for index, units in enumerate(views):
            for before, after, moved, evidence, prior, new in _arrangements(tables,kinds,proxy,h,units,locked):
                lo, hi = before[0].start, before[-1].stop
                if before[0].role == "H" and len(before) == 2 and after[-1].role == "H":
                    if hi >= len(tree) or tree[hi].pos == "PUNCT":
                        continue
                order = (original[:lo] + tuple(k for g in after for k in range(g.start,g.stop))
                         + original[hi:])
                if not _scope(tree,order,lo):
                    continue
                probs = [p for _,p in evidence]
                mean = sum(log(p/(1-p)) for p in probs)/len(evidence)
                context = _contextual(tables,kinds,after)-_contextual(tables,kinds,before)
                delta = _distance(tree,order)
                late = after[-1].role == "H" and before[-1].role != "H"
                early = after[0].role == "H" and before[0].role != "H"
                fee = (1.5 + .18*(len(evidence)-1) + .015*(hi-lo)
                       + .40*late + .26*early + .05*max(-5,min(8,delta))
                       - .34*max(-3.,min(3.,mean)) - .11*max(-5.,min(5.,context)))
                audit = dict(roles=[g.role for g in before], moved=moved, head=kinds[1],
                             relation=tree[h].rel,distance=len(evidence),
                             support=min(n for n, _ in evidence), probability=round(min(probs), 5),
                             logit=round(mean, 5),context=round(context, 5),length=delta,
                             late=late,early=early, span=hi-lo, prior=prior,target=new)
                yield _Draft(order, "packed" if index else "peripheral", round(max(.25,fee),4), audit)


def _local(tree, new, draft):
    """Accept noise on distant words if every moved word and arc is stable."""
    if len(tree) != len(new):
        return False
    order = draft.order
    moved = {k for i,k in enumerate(order) if i!=k}
    for i, t in zip(order,new,strict=True):
        n = tree[i]
        h = order[t.head] if t.head>=0 else -1
        if t.word.lower()!=n.word.lower():
            return False
        if n.pos == t.pos == "PUNCT":
            continue
        near = i in moved or h in moved or n.head in moved
        essential = ("root","nsubj","obj","iobj","aux","cop","mark","case","cc","ccomp","xcomp")
        if near or _rel(t) in essential or _rel(n) in essential:
            if h!=n.head or n.rel!=t.rel:
                return False
            if (n.pos != t.pos and {n.pos,t.pos} != {"NOUN","PROPN"}
                    or any(_feat(n,x)!=_feat(t,x) for x in ("Case","Number","Tense","Voice","Polarity"))):
                return False
    return True


def additions(sentence, language, model_dir, profile, parser=None):
    counts = Counter()
    prepared = _prepare(sentence, language)
    if not prepared:
        return (), counts
    tables = _load_profile(Path(profile).resolve())
    spans, words, locked = prepared
    if parser is None:
        parser = _load("ru",Path(model_dir or os.environ["WASSERMARK_UDPIPE"]).resolve())
    tree = parser.parse(words)
    counts["originals"] += 1
    if not tree:
        return (), counts
    fan, bounds = _topology(tree)
    islands = _islands(tree,bounds)
    proposals = {}
    for family in (_extra, _micro):
        for draft in family(tables, tree, fan, bounds, locked):
            counts["proposed"] += 1
            text = _spell(tree,spans,draft.order)
            if (text == sentence or text in proposals and proposals[text].cost <= draft.cost
                    or len(_TOKEN.findall(text)) != len(tree)
                    or local_edit(sentence,text,0,draft.kind,draft.cost) is None):
                continue
            proposals[text] = draft
    choices = []
    for text, draft in sorted(proposals.items(),key=lambda p:(p[1].cost,p[0]))[:24]:
        new = parser.parse(tuple(_TOKEN.findall(text)))
        counts["parsed"] += 1
        status = _agreement(tree,new,draft,islands)
        if not status and _local(tree,new,draft):
            status = "peripheral"
        if status:
            counts[status] += 1
            counts["retained"] += 1
            edit = SyntaxEdit(text,"linear-"+draft.kind,draft.cost)
            choices.append(_Result(edit,dict(draft.evidence,status=status)))
    return tuple(choices), counts
