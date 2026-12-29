"""K2. Deterministic reranking of the exact K vocabulary, no new candidates."""
from __future__ import annotations

from collections import defaultdict
from math import log2, sqrt
from unicodedata import normalize

from wassermark.prose_topics import (_HIDE, _LETTERS, _TOKEN, _BOUNDARY,
                                      _PROPER, _fold, _morph)
from .legacy import _occurrences, topics


def _forms(text):
    """Lower-case content forms by sentence. No text leaves the function."""
    morph = _morph()
    seen = {}
    sent = 0
    for m in _TOKEN.finditer(_HIDE.sub(' ', normalize('NFKC',text))):
        token = m.group()
        if token[0] in _BOUNDARY:
            sent += 1
        elif _LETTERS.fullmatch(token.casefold()) and (token.islower() or token.istitle()):
            if token not in seen:
                p = morph.parse(token)[0]
                seen[token] = (_fold(p.normal_form) if
                    p.is_known and p.tag.POS in ('NOUN','ADJF','VERB','INFN','PRTF')
                    and not (_PROPER & p.tag.grammemes) else '')
            if seen[token]:
                yield sent, seen[token]


def similar(a, b):
    """First-letter overlap is fallible evidence, not a proof of derivation."""
    if a == b:
        return 0.
    short = min(len(a),len(b))
    m = 0
    while m < short and a[m] == b[m]:
        m += 1
    if m == short == 3 and max(len(a),len(b)) >= 5:
        return .65
    if m < 4:
        return 0.
    return min(1., (m-2)/4) * min(1., (m+1)/short)


def derived(text, *, return_inventory=False):
    inventory = list(_occurrences(text))
    forms = {}
    by_term = defaultdict(list)
    for i, s, w, cue in inventory:
        key = _fold(w)
        if key not in forms or "ё" in w:
            forms[key] = w
        by_term[key].append((i,s,cue))
    # Exactly preserve the K cut when there is a long tail.
    if len(forms) > 64:
        forms = {_fold(w):w for w in topics(text)}
    if not forms:
        return ([],inventory) if return_inventory else []
    derivations = defaultdict(set)
    for s, w in _forms(text):
        derivations[w[:3]].add((s,w))
    anchors = {}
    for key in forms:
        seq = by_term[key]
        local = {s for _,s,_ in seq}
        related = defaultdict(float)
        for sent, other in derivations[key[:3]]:
            weight = similar(key,other)
            if sent in local:
                weight *= .35
            related[sent] = max(weight, related[sent])
        anchors[key] = (1.7*log2(len(seq)) + 1.2*log2(len(local))
                        + 1.9*log2(1+sum(related.values())))
    spread = defaultdict(float)
    for key in forms:
        for i,s,_ in by_term[key]:
            for j,u,w,_ in inventory:
                other = _fold(w)
                if i != j and s == u and other in anchors and abs(i-j) <= 6:
                    spread[key] += min(2.,anchors[other]) / sqrt(1+abs(i-j))
    def rank(key):
        seq = by_term[key]
        first, sent, _ = seq[0]
        early = 1.15/sqrt(1.+sent) + .4/sqrt(1.+first/12)
        score = (anchors[key] + early + .55*log2(1.+spread[key])
                 + .21*any(d for _,_,d in seq) + .025*min(len(key),12))
        return -score, first, key
    result = [forms[k] for k in sorted(forms,key=rank)]
    return (result,inventory) if return_inventory else result
