from itertools import product
import pytest
from types import SimpleNamespace
from wassermark.combined import CombinedKey, Costs, Hit, Scores
from wassermark.joint_reader import JointKey, JointReader, allocate
from wassermark import entities as ep


class Toy:
    def encode(self,text,*,add_special_tokens):
        return SimpleNamespace(ids=[ord(c) for c in text])


def test_serialization_and_legacy_separation():
    k=JointKey.fresh()
    v=k.to_bytes()
    assert k==JointKey.from_bytes(v)
    assert k!=JointKey.fresh()
    assert k.prose.hex() not in repr(k)
    with pytest.raises(ValueError):
        JointKey.from_bytes(v[:-1])
    with pytest.raises(ValueError):
        JointKey.from_bytes(v[:5]+bytes(160)+v[165:])
    with pytest.raises(ValueError):
        JointKey.demo(2).to_bytes()
    with pytest.raises(ValueError):
        JointReader(Toy(),CombinedKey.fresh())


def test_prices_are_public_and_bounded():
    for m in product([0,1,2,3,7,160],repeat=3):
        for g in (0.,.00005,.000181,.0005,.00091,.000999):
            base=Costs(0.,0.,g)
            adj=allocate(base,m)
            assert base.total<=adj.total<=.001
            max_t=sum(min(v,2) for v in m)
            possible=[ep.bound(m,t) for t in range(4,max_t+1) if g+ep.bound(m,t)<=.001]
            assert adj.entities==(possible[0] if possible else 0.)
    assert allocate(Costs(0.,0.,0.),(1,2,1)).entities>.0008
    assert allocate(Costs(0.,0.,.0003),(1,2,1)).entities==0.


def test_joint_preserves_4_of_6_and_refuses_competing_payload():
    k=JointKey.demo(2039)
    reader=JointReader(Toy(),k)
    txt="Lena from Oslo got a sweater. Another person bought a bucket."
    hit=reader.detect(txt)
    assert hit.detected and hit.bits==16 and hit.value==2026
    base=Scores(Costs(0,0,0),(),Hit("prose",8,5,.00003))
    combined=reader.extend(base,ep.extract(txt))
    assert combined.decide().reason=="conflict"
    with pytest.raises(ValueError):
        combined.decide(rule="equal")
    assert reader.extend(base,ep.extract("Just a bag.")).decide()==base.decide()
