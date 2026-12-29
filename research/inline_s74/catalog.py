"""Re-use only the publicly recorded S70 control positions, never the ratings."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import process_time

from research.inline_s70.operators import Edit, Local, SCOPE, _vectors, upper
from research.inline_s70.resources import Resources, _POS, normalize, parses
from research.phrase_s65.patches import sentences
from research.phrase_s65.transfer import Rules

HERE = Path(__file__).parent
ORIGIN = HERE.parent/"inline_s70"


def load(name, parent=HERE):
    return (json.loads((parent/name).read_text(encoding="utf-8")))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                    encoding="utf-8")


def sort_order(doc, intervention):
    line, word = intervention[:2]
    return sha256(f"S74-a|{doc}|{line}|{word}".encode("ascii")).digest()


def probe_order(tree, i):
    head = tree[i].head

    def key(j):
        if j == head:
            priority = 0
        elif tree[j].head == i:
            priority = 1
        elif head >= 0 and tree[j].head == head:
            priority = 2
        else:
            priority = 3
        return priority, abs(j-i), j

    return sorted((j for j,t in enumerate(tree)
                   if j != i and t.pos in {"ADJ","NOUN","ADV","VERB","PROPN"}),key=key)[:2]


def lemma_for(lexicon, old, form, pos):
    """Match the sense index that actually connects the pair."""
    senses = lexicon.by_word[normalize(old)]
    for p in parses(normalize(form)):
        lemma = normalize(p.normal_form)
        if p.tag.POS == _POS[pos] and lexicon.by_word.get(lemma,set()) & senses:
            return lemma
    # Without a traceable form there will be no bidirectional probe.
    return None


def alternatives(local, op):
    _, i, stop, family, source, incumbent = op
    n = local.tree[i]
    assert family == "word" and stop == i+1 and n.text == source
    r = local.resources
    proposals = []
    for form, (risk, ambiguity, resources, _, freq) in r.lexicon.proposals(n.text,n.lemma,n.pos):
        if normalize(form) in SCOPE or freq < 240:
            continue
        cosine, drift = _vectors(r.navec, local.tree, i, form)
        cost = risk+round(10*(1-cosine))+round(20*max(0.,-drift))+5
        form = upper(form) if not i else form
        proposals.append((form != incumbent,cost,form,cosine,ambiguity,resources))
    seen = {normalize(source)}
    result = []
    for _, cost, form, cosine, amb, sources in sorted(proposals):
        if normalize(form) in seen:
            continue
        edit = Edit(i,i+1,form,"word",cost,False,(i,))
        err, _ = local.test([edit],single=True,soft=True)
        if err:
            continue
        seen.add(normalize(form))
        result.append(dict(word=form, lemma=lemma_for(r.lexicon,n.lemma,form,n.pos),
                           cosine=round(cosine,7), cost=cost, ambiguity=amb, sources=sources))
        if len(result) == 4:
            break
    assert result and incumbent == result[0]["word"]
    return result


def build(r):
    docs = load("source.json",ORIGIN)
    data = load("new.json",ORIGIN)
    rows = []
    for text,record in zip(docs,data,strict=True):
        doc = text["id"]
        assert doc == record["id"]
        lines = sentences(text["text"])
        operations = sorted((p for p in record["R"]["interventions"] if p[3]=="word"),
                            key=lambda p: sort_order(doc,p))
        assert len(operations) >= 7
        locals_ = {}
        for k, op in enumerate(operations):
            j, i = op[:2]
            if j not in locals_:
                locals_[j] = Local(r, lines[j].strip(), Rules({},{}))
            local = locals_[j]
            n = local.tree[i]
            rows.append(dict(doc=doc, sentence=j, position=i, review=k < 7,
                             original=n.text, pos=n.pos, lemma=normalize(n.lemma),
                             probes=probe_order(local.tree,i), choices=alternatives(local,op)))
        r.clear()
    assert len(rows)==102 and sum(r["review"] for r in rows)==42
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("home","udpipe","order","dest"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    start = process_time()
    rows = build(Resources(a.home,a.udpipe,a.order))
    save(a.dest,rows)
    print("sites",len(rows),"candidates",sum(len(s["choices"]) for s in rows),
          "cpu",round(process_time()-start,2),"KiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
