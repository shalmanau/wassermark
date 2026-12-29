from itertools import product
from types import SimpleNamespace
import numpy as np
from wassermark.wordcode import words
from research.phrase_s65.engine import rank
from .projection import MODES, POLICIES, upper
from .grid import choose,compose,table,vectors
from .probe import edits


def toy():
    return [[SimpleNamespace(text=" "+s,seq=tuple(words(s)),edits=e) for s,e in row] for row in [
        [("он принял решение",0),("он решил",2),("решение он принял",2)],
        [("вчера вечером",0),("вечером",1),("прежде",2)],
        [("в парке",0),("за городом",2),("дома",2)]]]


def test_positions():
    for name,p in POLICIES.items():
        other=next(t for t in ("посторонний","заменитель","включение","заметка","проверяемый")
                   if not p.limit or not p.keep(t))
        for n in range(1,8):
            for source in product(("да", "заменяемый"),repeat=n):
                seq=list(source)
                rep,bound=p.project(seq)
                if not rep:
                    continue
                counts={k:0 for k in ("delete","replace","insert")}
                for k,s in edits(seq,other):
                    counts[k]+=p.project(s)[0]==rep
                assert tuple(counts.values())==bound


def test_product_oracle():
    rows=toy()
    for p in POLICIES.values():
        raw=vectors(rows,3,p)
        reference=[]
        for path in product(range(3),repeat=3):
            cost=sum(row[j].edits for row,j in zip(rows,path,strict=True))
            if cost>3:
                continue
            assert choose(rows,3,len(reference))==list(path)
            seq=words(compose(rows,path))
            rep,stable=p.project(seq)
            ref=rank(" ".join(rep).encode()) if rep else -1
            got=raw[len(reference)]
            assert tuple(got)==(ref,cost,len(seq),*stable)
            reference.append((seq,cost))
        assert len(raw)==len(reference)
        assert len(set(raw["addr"]))<=upper(rows,3,p)
        joint=[]
        best=[]
        costs=[]
        for z in range(100):
            options=[]
            for j,(seq,cost) in enumerate(reference):
                if p.reading(" ".join(seq),z,"mark")==0:
                    d,r,a=p.project(seq)[-1]
                    options.append((cost,-min(d/len(seq),r/len(seq),a/(len(seq)+1)),j))
            if options:
                joint.append(-min(options)[1])
                best.append(-min(x[1] for x in options))
                costs.append(min(options)[0])
        outcome=table(raw,"mark")
        assert outcome["possible"]==len(costs)
        assert np.isclose(outcome["joint"],sum(joint)/100)
        assert np.isclose(outcome["upper_joint"],sum(best)/100)
        assert np.isclose(outcome["cost"],np.mean(costs) if costs else 0)


def test_nominal_over_all_shifts():
    p=POLICIES["A4"]
    for s in ("ты и я", "сложностей много и план готов"):
        for profile in ("mark","letters"):
            m,f=MODES[profile]
            answers=[x for z in range(m*f) if (x:=p.reading(s,z,profile)) is not None]
            assert sorted(answers)==list(range(m))
    assert POLICIES["A4-0"].reading("длина слова",0) is None
