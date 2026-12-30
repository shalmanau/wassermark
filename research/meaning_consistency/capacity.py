"""Upper bounds only for isolated edits and the exact fixed translation projection."""
from collections import Counter,defaultdict
from math import log2


def ceiling(rows):
    counts=Counter(r['sid'] for r in rows)
    choices=defaultdict(set)
    for r in rows:
        assert bool(r['delta_class'])==r['signal']
        if r['signal']:
            choices[r['sid']].add(r['delta_class'])
    return dict(candidates=len(rows),sentences=len(counts),
                exact=sum(r['exact'] for r in rows),signal=sum(r['signal'] for r in rows),
                distinct=sum(len(x) for x in choices.values()),active=len(choices),
                before_bits=round(sum(log2(1+n) for n in counts.values()),4),
                pivot_bits=round(sum(log2(1+len(v)) for v in choices.values()),4))


def per_document(rows):
    out=[]
    for doc in sorted({r['doc'] for r in rows.values()}):
        candidates=[r for r in rows.values() if r['doc']==doc]
        good=[r for r in candidates if r['same']>0]
        both=[r for r in good if r['smooth']>0]
        for name,accepted in [('raw',candidates),('same',good),('both',both)]:
            out.append(dict(doc=doc,gate=name,**ceiling(accepted)))
    return out
