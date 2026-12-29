"""S44 sanity checks. No external tokenizer or corpus required."""
import itertools
import json
from functools import lru_cache

from research.editor_words.extract import HERE, aligned, isolated, manifest, overwrite
from research.editor_words.score import summary


def brute(a,b):
    @lru_cache(None)
    def paths(i,j):
        if i==len(a) and j==len(b):
            return 0,[set()]
        options = []
        for u,v in ((1,0),(0,1),(1,1)):
            if i+u>len(a) or j+v>len(b):
                continue
            cost,tail = paths(i+u,j+v)
            extra = int(u!=v or a[i]!=b[j])
            edge = {(i,j)} if u==v else set()
            options.extend((cost+extra,p|edge) for p in tail)
        minimum = min(c for c,_ in options)
        return minimum,[p for c,p in options if c==minimum]

    d,ps = paths(0,0)
    common = set.intersection(*ps)
    chosen = []
    left = [(a[i-1],a[i+1]) for i in range(1,len(a)-1)]
    right = [(b[j-1],b[j+1]) for j in range(1,len(b)-1)]
    for i,c in enumerate(left,1):
        if left.count(c)!=1 or right.count(c)!=1:
            continue
        j = right.index(c)+1
        if a[i]==b[j]:
            continue

        def match(k):
            return all((i+t,j+t) in common and (t==0 or a[i+t]==b[j+t])
                       for t in range(-k,k+1))

        if match(1):
            chosen.append((i,j,match(2)))
    return d,len(ps),chosen


def test_alignment_against_explicit_paths():
    strings = [s for n in range(5) for s in itertools.product("ab",repeat=n)]
    strings.append(tuple("abcde"))
    strings.append(tuple("abzde"))
    for a,b in itertools.product(strings,repeat=2):
        desc,chosen = isolated(a,b)
        assert (desc["distance"],int(desc["paths"]),chosen)==brute(a,b)


def test_punctuation_and_repetition():
    a = "Как, кот бежал быстро — ёж!"
    edits = aligned(a,"как кот шёл быстро еж")["edits"]
    assert len(edits)==1 and edits[0]["context2"]
    assert overwrite(a,edits)=="Как, кот шёл быстро — ёж!"
    assert not aligned("a b c a d c","a e c a d c")["edits"]


def test_locked_counts_and_curves():
    data = manifest()
    assert data==json.loads((HERE/"edits.json").read_bytes())
    assert sum(len(r["edits"]) for r in data)==31
    scores = json.loads((HERE/"scores.json").read_bytes())
    agg = summary(scores)
    assert agg==json.loads((HERE/"results.json").read_bytes())
    assert [len(g["eligible"]) for g in agg[0]["marked"].values()]==[2,5,5]
    assert all(not g["lost"] for row in agg[:2] for g in row["marked"].values())
    assert agg[3]["marked"]["tracks"]["curves"]["2"]["retained"]=={"0":3,"1":2,"2":3}
    assert agg[3]["marked"]["tracks"]["lost"]==[10]
    assert agg[2]["marked"]["clockmark"]["lost"]==[8]
