import pytest
from types import SimpleNamespace
from wassermark.joint_reader import JointKey, JointCosts, JointReader
from wassermark.relation_reader import RelationReader, allocate
from wassermark.relation_payload import structural_cost


class Toy:
    def encode(self,text,*,add_special_tokens):
        return SimpleNamespace(ids=[ord(c) for c in text])


def test_fee_is_public_bounded_and_declines_impossible_costs():
    base=JointCosts(.000122,.0001,.00052,.00002)
    assert allocate(base,0) is base and allocate(base,.0011) is base
    with pytest.raises(ValueError):
        allocate(base,-.001)
    for x in [1.e-9,1.e-6,.0001,.0003,.00051,.0009999]:
        u=allocate(base,x)
        assert u.game==x and u.total<=.001
        assert u.order in (0,base.order)
        assert u.editorial in (0,base.editorial)
    assert allocate(base,.00051).editorial==0


def test_read_raw_lengths_and_retyping():
    k=JointKey.demo(2039)
    r=RelationReader(Toy(),k)
    for msg in (None,b"x",b"AB",bytes(3),b"Quiz",b"hello",b"school",b"student",
                "парк".encode(),b"\xff"*8):
        n=8 if not msg or len(msg)<=4 else 10
        text=r.game.encode(msg,animals=n)
        detected=r.detect(text.lower())
        assert 0<structural_cost(text)<=.001
        assert detected.detected and "game" in detected.channels
        assert detected.bits==len(msg or b"")*8
        assert detected.value==(int.from_bytes(msg,"big") if msg else None)
    a="Zoe in Vienna and Lena in Oslo picked a bucket and a sweater."
    assert r.detect(a)==JointReader(Toy(),k).detect(a)


def test_public_routing_suppresses_spurious_prose_on_both_outcomes(monkeypatch):
    from research.combined7.controls import corpus
    from wassermark.relation_reader import RoutedReader
    k=JointKey.demo(632823)
    r=RoutedReader(Toy(),k)
    assert r.detect('A short note.')==JointReader(Toy(),k).detect('A short note.')
    def check_for_leak(*args,**kwargs):
        raise AssertionError('The ordinary check cannot run in an observed game')
    monkeypatch.setattr(JointReader,'evaluate',check_for_leak)
    for n in (8,10):
        for label,text in [(True,r.game.encode(b'Hi',animals=n)),(False,next(corpus(n)))]:
            scores=r.evaluate(text)
            assert scores.costs.game>0 and scores.prose.p==1
            for a in (.001,.01):
                z=scores.decide(a)
                assert z.detected==label
                assert z.channels==(('game',) if label else ())


def test_r7c_auto_theme_and_unrelated_text():
    from wassermark.relation_reader import ThemedReader
    key=JointKey.demo(632951)
    r=ThemedReader(Toy(),key)
    for theme in ("concert","picnic"):
        for n in (8,10):
            for msg in (None,b'code'):
                text=r.game.encode(msg,animals=n,theme=theme)
                for a in (.001,.01):
                    got=r.detect(text,alpha=a)
                    assert got.detected and got.channels==("game",)
                    assert got.bits==8*len(msg or b"")
                    assert got.value==(int.from_bytes(msg,"big") if msg else None)
                    assert got.p<=.001
    for s in ("", "A note from the library.", "A bird wears a red scarf."):
        assert r.detect(s)==JointReader(Toy(),key).detect(s)
