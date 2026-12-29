from collections import Counter
import itertools
from types import SimpleNamespace
import numpy as np
import pytest

from .archive import collision, lexical_mass, timeline


def test_minimum_vs_all_permutations():
    # Ignore token 0. For a common denominator d, permutations of d replicas
    # suffice by Birkhoff or total unimodularity of bipartite flow.
    for n in range(1,6):
        laws=list(itertools.combinations_with_replacement(range(3), n))
        for a,b in itertools.product(laws,repeat=2):
            def tally(ids):
                return {x:v/n for x,v in Counter(ids).items() if x}
            risk,bound=collision(tally(a),tally(b))
            products=[sum(u==v and u!=0 for u,v in zip(a,p))/n
                      for p in itertools.permutations(b)]
            assert bound == pytest.approx(min(products))
            assert risk == pytest.approx(np.mean(products))


def test_different_ids_can_be_the_same_word():
    s=SimpleNamespace(options=[1,2,3],prob=[.25,.25,.5])
    assert lexical_mass(s,{1:"a",2:"a",3:None}.get)=={'a':.5}
    assert collision({},{"a":1}) == (0.,0.)


class Fake:
    pieces=['ĠA','Ġa','!', 'ĠB', 'ĠC', 'Ġb','ĠThat','Ġthat', 'Ġra','bbit','Ġrabbit']
    def id_to_token(self,i):
        return self.pieces[i]
    def decode(self,ids,*,skip_special_tokens):
        return ''.join(self.pieces[i] for i in ids).replace('Ġ',' ')


def test_lag_and_same_call_are_distinct():
    def s(i,f):
        return SimpleNamespace(token=i,forward=f,selected=0,prob=[1.])
    seq = [s(0,1),s(1,1),s(2,2),s(3,3),s(4,4),s(5,5),s(6,7),s(7,6),s(8,8),s(9,10),s(10,9)]
    n,pairs,distances=timeline(Fake(),seq)
    assert n==9 and distances==[]
    assert [(p["word"],p["same"],p["unseen"],p["exceptional"]) for p in pairs] == [
        ('a',True,True,False),('that',False,True,True),('rabbit',False,True,False)]
