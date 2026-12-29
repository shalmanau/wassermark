from fractions import Fraction as F
from itertools import product, permutations
from math import comb

import pytest

from .public import components,performance,prepare,public


def test_full_group_rounding():
    # Three public classes of three texts, two occupied, two hidden items
    # per occupied class. Enumerate both labels for every key allocation.
    N=3
    for marks in product(range(3),repeat=3*N):
        for label in (1,2):
            populations=[marks[lo:lo+N].count(label) for lo in range(0,len(marks),N)]
            mixed=[F(n,N) for n in populations]
            full=[F(comb(n,2),comb(N,2)) for n in populations]
            for i,j in permutations(range(3),2):
                assert 1-(1-full[i])*(1-full[j])<=1-(1-mixed[i])*(1-mixed[j])


def test_projected_read_joint():
    # Two distinct texts have class b. The writer must choose the better one
    # without using the edited label; an external class competes with none.
    h=['b','b','a','c']
    laws={'internal':[{'a':F(1)}, {'b':F(1,2),'c':F(1,2)},
                      {'c':F(1,3),'a':F(2,3)},{'a':F(1)}],
          'extra':[{'e':F(1)},{'b':F(1,2),'e':F(1,2)},{'c':F(1)},{'a':F(1)}]}
    assert prepare(h,laws)==[2,1,3]
    for params in ((1,4),(2,5)):
        p=F(*params)
        pred=performance(h,laws,p)
        for name,rows in laws.items():
            clean=same=chance=F()
            for marks in product(range(2),repeat=4):
                probability=p**sum(marks)*(1-p)**(4-sum(marks))
                good={letter for hit,letter in zip(marks,'abce') if hit}
                i=next((k for k in (2,1,3) if h[k] in good),None)
                if i is not None:
                    clean+=probability
                    for j,v in rows[i].items():
                        if j==h[i]:
                            same+=probability*v
                        elif j in good:
                            chance+=probability*v
            assert pred['pclean']==float(clean)
            assert pred[name]['same']==float(same)
            assert pred[name]['chance']==float(chance)
            assert pred[name]['q']==float(same+chance)


def test_one_document_projection():
    assert components(['быстро','с большой скоростью','скоро'])==[0,1,0]
    assert components(['в этом месяце','в том месяце','в том году'])==[0,0,0]
    assert public('A. B. C. D.','edge1')==public('A. C. D.','edge1')
    assert public('A. B. C. D.','edge2')!=public('A. C. D.','edge2')
    assert public('Проза.','components')==()
    with pytest.raises(ValueError):
        public('Проза.','not-a-test')
