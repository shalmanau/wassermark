"""Small algebra, segmentation and cycle checks. No extra articles or model calls."""
from functools import reduce
from itertools import product
from operator import xor
from random import Random

from .reader import Canonical, Orbit, PivotReader, language, orbit
from .solver import Variant, optimum, separate
from .translations import Translations


def test_cycle_and_cutoff():
    f = {'a':'z','z':'r','r':'x','x':'r'}.__getitem__
    assert orbit('a',f,4)==Orbit('r',4,2,2)
    assert orbit('a',f,3)==Orbit('x',3,None,None)
    assert orbit('z',f,3).form==orbit('x',f,2).form=='r'
    assert orbit('z',lambda y:y,1)==Orbit('z',1,0,1)


def test_all_small_functions():
    states = ('a','b','c','d')
    for targets in product(states, repeat=len(states)):
        step = dict(zip(states, targets, strict=True)).__getitem__
        for start in states:
            for n in range(1,5):
                p,q = orbit(start, step, n), orbit(step(start), step, n)
                if p.period is not None:
                    assert p.form==q.form and p.period==q.period
                if n==4:
                    assert p.period is not None


def test_modes_and_rejection():
    next_state = {'z':'x','x':'h','h':'h'}.__getitem__
    canonical = Canonical(next_state, lambda t:t, limit=2)
    assert canonical.mapped('z','pivot')=='z'
    assert canonical.mapped('z','strict') is None
    assert canonical.mapped('z','last')=='h'
    assert canonical.mapped('x','strict')=='h'
    for mode in ('pivot','strict','last'):
        for bits in (4,8):
            reader = PivotReader(canonical, mode, 2027, bits)
            assert reader('') is None
            assert reader('..?!') is None
            assert reader('повтор '*20) is None
    assert language('RU ёж') is None
    assert language('CC BY Москва')=='ru'
    assert language('Moscow, РФ')=='en'


def test_boundary():
    assert not separate([Variant('Mr.',1)],[Variant('Smith.',2)])
    assert separate([Variant('Alpha.',1)],[Variant('Beta.',2)])


def test_dp():
    rng = Random(970)
    for width in (2,4,8):
        for _ in range(10):
            rows = [{rng.randrange(1 << width):rng.randrange(200) for _ in range(4)}
                    for _ in range(5)]
            expected = [None]*(1 << width)
            for item in product(*(row.items() for row in rows)):
                tag = reduce(xor, (v for v,_ in item), 0)
                cost = sum(c for _,c in item)
                if expected[tag] is None or expected[tag]>cost:
                    expected[tag] = cost
            assert optimum(rows,width)==expected
            assert all(v is None for v in optimum([*rows,{}],width))


def test_cache_horizon_independent():
    existing = dict(t={'a':'b','b':'c','c':'c'},u={t:t for t in 'abc'})
    api = Translations(None, existing)
    assert api.canonical(2).cycle('a').period is None
    assert api.canonical(3).cycle('a').period == 1


def test_skip_transient_boundary():
    from .extended import consistent, restrict

    f = {'a':'b','b':'c','c':'d','d':'d'}.__getitem__
    canonical = Canonical(f,lambda t:t,limit=2)
    assert canonical.mapped('a','skip')==''
    assert canonical.mapped('b','skip')==''
    assert canonical.mapped('c','skip')=='d'
    assert consistent('a',canonical)
    assert not consistent('b',canonical)
    options = [[Variant(s,0) for s in 'abcd']]
    assert [v.english for v in restrict(options, canonical)[0]]==['a','c','d']


def test_skip_zero_block():
    from .solver import solve

    canonical = Canonical(lambda t:t+'x', lambda t:t, limit=1)
    groups=[[Variant('a',0)]]
    assert solve(groups,canonical,'skip',2027,4)['syndromes']==1
    assert solve(groups,canonical,'strict',2027,4)['syndromes']==0


def test_skip_full_postfilter_refusal():
    from .stats import summarize

    row=dict(mode='safe', reader_mode='skip', bits=4, masks=[-1]*16,
             edits=48,stats=dict(postfilter_refusal=16,sender_refusal=16),
             trace={ch:'--'*16 for ch in ('clean','mt','back')})
    summary=summarize(row)
    assert summary['sent']==summary['edits']==0
    assert summary['postfilter_refusal']==16


def test_wider_labels():
    from research.meaning_joint import codec, byte_codec
    from .symbol import offset, signature

    tokens=['A','b','c','c']
    for seed in codec.SEEDS:
        for module,width in [(codec,11),(byte_codec,15)]:
            assert offset(seed,width)==module.offset(seed)
            assert signature(tokens,seed)&((1<<width)-1)==module.signature(tokens,seed)


def test_projection_cost():
    from .quality import INF, best
    from .solver import Variant
    from .symbol import signature

    groups=[[Variant('a',1),Variant('b',2)],[Variant('c',4),Variant('b',8)]]
    score=best(groups,2027)
    for width in (2,4,8):
        mask=(1<<width)-1
        table={}
        for a,b in product(*groups):
            word_score=signature([a.english,b.english],2027)&mask
            table[word_score]=min(table.get(word_score,INF),a.cost+b.cost)
        reduced=score.reshape(-1,1<<width).min(axis=0)
        assert [table.get(i,INF) for i in range(1<<width)]==reduced.tolist()


def test_boundary_preselection():
    from .boundary import stable

    u={'Alpha.':'Mr.','Beta.':'Good.','Gamma.':'End.','Delta.':'Too. Many.'}
    c=Canonical(lambda s:s,u.__getitem__,limit=4)
    first=[Variant('Alpha.',1),Variant('Beta.',2),Variant('Delta.',5)]
    second=[Variant('Gamma.',3)]
    result,stats=stable([first,second],c)
    assert result==[[Variant('Beta. Gamma.',5)]]
    assert stats['single_rejected']==1 and stats['rejected_pairs']==1 and stats['merged']==1


def test_spaced_quote_preserved():
    from wassermark.abstract_code import split
    from .segments import quoted

    parts=['One. "','Two.']
    text=' '.join(parts)
    assert split(text)==[text]
    assert quoted(text)==parts
    for plain in ('Mr. Jones. Again.', 'One. "Two."', 'A. Smith. Next?', 'One." Two.'):
        assert quoted(plain)==split(plain)


def test_spaced_quote_can_keep_pair():
    from .boundary import stable
    from .segments import quoted

    c=Canonical({'Alpha.':'One. "','Beta.':'Two.'}.__getitem__,lambda t:t,limit=4,parse=quoted)
    groups=[[Variant('Alpha.',1)],[Variant('Beta.',2)]]
    assert stable(groups,c)[0]==groups
