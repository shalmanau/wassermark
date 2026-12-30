"""Small algebra and permutation checks. No extra linguistic observations."""
from math import isclose

from .blind import permutation
from .ranking import ranks
from .scores import assess, parity, parts
from .translate import evaluate


def test_identical_target():
    metrics=assess(-.21,-.37,-.21,-.37,8,8)
    assert metrics['common']==-.37
    assert isclose(metrics['worst'],-.16)
    assert isclose(metrics['total'],-1.28)
    assert metrics['nmt']>1
    assert assess(-.01,-.01,-.01,-.01,2,2)['nmt']==1


def test_swap():
    a,b,c,d=-.2,-.25,-.61,-.3
    assert assess(a,b,c,d,4,12)==assess(d,c,b,a,12,4)


def test_matrix():
    row={'id':1,'s':'x','t':'y'}
    outputs={'x':('u',),'y':('v','w')}
    table={('x',('u',)):-.1, ('y',('u',)):-.4,
           ('x',('v','w')):-.7,('y',('v','w')):-.2}
    q=parts(row,outputs,table,{('u',):'u', ('v','w'):'v w'})
    assert [q[k] for k in ('a','b','c','d','nu','nv')]==[-.1,-.4,-.7,-.2,2,3]
    assert q['signal'] and not q['exact'] and not q['exact_tokens']


def test_word_signal():
    from research.meaning_joint.codec import words
    from collections import Counter

    for s in ('', 'A a b.', 'Ё е ß! ss; Я １２. 12', 'α: β?'):
        expected={t for t,n in Counter(words(s)).items() if n%2}
        assert parity(s)==expected
    assert parity('A b')==parity('b A c c')
    assert parity('A b')!=parity('b A c')


def test_midranks():
    data=[{'id':i,'score':x} for i,x in enumerate((2,0,4,2,3))]
    assert ranks(data,'score')=={0:3.5,1:5.,2:1.,3:3.5,4:2.}


def test_blind_union_and_extension():
    same={k:list(range(100)) for k in range(6)}
    unique={k:list(range(k*100,k*100+100)) for k in range(6)}
    for group,n in [(same,50),(unique,60)]:
        a=permutation(group)
        assert len(a)==n and a==permutation(group)
        ids={i for i,_ in a}
        assert len(ids)==n and all(set(seq[:10])<=ids for seq in group.values())


def test_scoring_eos():
    from types import SimpleNamespace
    class TinyNetwork:
        def score_batch(self,source,target,max_input_length):
            assert source==[['z','</s>']] and target==[['v','w']] and max_input_length==0
            return [SimpleNamespace(tokens=['v','w','</s>'],log_probs=[-.1,-.3,-.2])]
    inputs={'x':['z','</s>']}
    key=('x',('v','w'))
    result,_=evaluate(TinyNetwork(),inputs,[key],1)
    assert isclose(result[key],-.2)


def test_concordance():
    from .discrimination import auc
    rows=[dict(id=i,score=s) for i,s in enumerate([8,5,5,2])]
    assert auc(rows,'score',[True,True,False,False])==.875
    assert auc(rows,'score',[False,True,False,True])==.125
    assert auc(rows,'score',[True]*4) is None


def test_capacity_collisions():
    from .capacity import ceiling
    rows=[dict(sid=i,signal=bool(k),delta_class=k,exact=not k)
          for i,k in [(1,0),(1,3),(1,3),(2,5),(2,6),(2,7)]]
    r=ceiling(rows)
    assert r['before_bits']==4 and r['pivot_bits']==3
    assert r['distinct']==4 and r['active']==2


def test_local_binary_kl():
    from math import log
    from .local import path

    a, b = [log(.75), log(.5)], [log(.25), log(.5)]
    u = path(a, b)
    assert u == path(b, a) and u['clipped'] == 0
    assert isclose(u['peak'], .5 * log(3)) and u['mass'] == u['peak']
    assert path(a, a)['mass'] == 0
    assert path([0.], [-1.e3])['clipped'] == 2


def test_local_coarsening():
    from math import log
    from .local import path

    # A change in the split of the remaining mass is invisible to the binary proxy.
    p, q = [.5, .15, .35], [.5, .35, .15]
    full = sum((x - y) * (log(x) - log(y)) / 2 for x, y in zip(p, q))
    assert path([log(p[0])], [log(q[0])])['peak'] == 0 < full
    for x, y in zip(p, q):
        assert path([log(x)], [log(y)])['peak'] <= full


def test_local_record_checks():
    from .local import measure

    initial = dict(inputs={}, metadata={}, corpus={}, version='', tokenizer='', batch=1,
                   rows=[dict(id=4, nu=1, nv=1, exact_tokens=True,
                              a=-.8, b=-.4, c=-.8, d=-.4)])
    traces = [[4, [-.8], [-.4], [-.8], [-.4]]]
    result = measure(initial, initial, traces)
    assert result[0]['u'] == result[0]['v']
    try:
        measure(initial, {**initial, 'metadata': {'extra': 1}}, traces)
    except ValueError as exc:
        assert 'metadata' in str(exc)
    else:
        raise AssertionError('Changed paths went unnoticed')


def test_archive_splice():
    from .archive import replacement

    for a, b in [('aaa', 'aaaa'), ('a', 'b'), ('abc', 'ac'),
                 ('', 'x'), ('x', ''), ('А ёлка', 'А елка')]:
        start, end, extra = replacement(a, b)
        assert a[:start] + extra + a[end:] == b
    assert replacement('А ёлка', 'А елка') == (2, 3, 'е')
