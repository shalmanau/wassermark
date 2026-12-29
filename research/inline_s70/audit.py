"""Model-free replay from the committed interventions, including evidence cost."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import comb

from research.phrase_s65.engine import R,Q,targets,rank,mass
from research.phrase_s65.patches import sentences
from research.prose_model.syntax import distance
from research.prose_model.trees import ATOM
from wassermark.wordcode import words

from .cube import MODES, prefix_free
from .measure import load


def surface(line,ops):
    tokens = list(ATOM.finditer(line))
    result = line
    at = len(tokens)
    for i,a,b,kind,before,after in sorted(ops,key=lambda p:p[1],reverse=True):
        assert b<=at
        a0,b0 = tokens[a].start(),tokens[b-1].end()
        assert result[a0:b0]==before
        result = result[:a0]+after+result[b0:]
        at = a
    return result


def variants(line,ops):
    reference = words(line)
    found = {}
    for k in range(len(ops)+1):
        for take in combinations(ops,k):
            s = surface(line,take)
            seq = tuple(words(s))
            assert seq not in found
            found[seq] = (s,distance(reference,seq),sum(op[3]=="word" for op in take))
    assert prefix_free(found)
    return found


def independent_mass(values,width,size=R):
    # Direct union of integer intervals. Split at zero before merging.
    intervals = []
    for h in values:
        lo = (-h)%size
        end = lo+width
        intervals.append((lo,min(size,end)))
        if end>size:
            intervals.append((0,end-size))
    tail = total = 0
    for a,b in sorted(intervals):
        total += max(0,b-max(a,tail))
        tail = max(tail,b)
    return total


def all_values(rows):
    if not rows:
        yield ()
        return
    for first in rows[0]:
        for rest in all_values(rows[1:]):
            yield first+rest


def run():
    data = load("new.json")
    docs = load("source.json")
    count = passed = checked = 0
    bounds = Counter()
    for d,entry in zip(docs,data,strict=True):
        assert d["id"]==entry["id"]
        parts = sentences(d["text"])
        for mode in MODES:
            rec = entry[mode]
            ops = rec["interventions"]
            groups = [[x for x in ops if x[0]==i] for i in range(len(parts))]
            assert rec["lengths"]==list(map(len,groups))
            assert rec["stress"]=="".join(surface(s,g) for s,g in zip(parts,groups,strict=True))
            rows = [variants(s,g) for s,g in zip(parts,groups,strict=True)]
            worst = sum(max(value[1] for value in options.values()) for options in rows)
            assert worst==rec["worst"] and worst<=entry["words"]//4
            count += sum(map(len,rows))
            if mode!="R":
                values = [rank(" ".join(w).encode()) for w in all_values(rows)]
                checked += len(values)
                assert len(values)==rec["channel"]["formal"]
                for profile in Q:
                    assert independent_mass(values,Q[profile])==rec["channel"][profile]["mass"]
                lo,hi = targets("agreed")[0]
                assert independent_mass(values,hi-lo)==rec["channel"]["agreed"]["mass"]
            for profile in ("one","agreed"):
                sizes = []
                for item in rec["channel"][profile]["trials"]:
                    if not item["target"]:
                        continue
                    costs = []
                    for line,opts in zip(sentences(item["text"]),rows,strict=True):
                        raw,cost,word_changes = opts[tuple(words(line))]
                        assert line==raw
                        costs.append((cost,word_changes))
                    assert sum(t[0] for t in costs)==item["edits"]
                    passed += 1
                    sizes.append(sum(t[1] for t in costs))
                if mode=="R" and profile=="one":
                    k = len(ops)
                    n = sum(p[3]=="word" for p in ops)
                    print(entry["id"],k,n,sizes)
                    for limit in range(12):
                        total = 2**(k-n)*sum(comb(n,j) for j in range(limit+1))
                        bounds[limit] += min(1,total*Q["one"]/R)
    print("verified row versions",count,"technically successful replays",passed,
          "whole P,U,D",checked)
    print("mean upper, R, cap on word changes",[(k,round(v/len(docs),6)) for k,v in bounds.items()])


if __name__=="__main__":
    run()
