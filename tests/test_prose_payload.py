from types import SimpleNamespace
import pytest
from scipy.special import gammaincc

from wassermark.prose_payload import ProsePayload, Decoding, select


class Toy:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[ord(c) for c in text])


def fixture():
    return {i:Decoding(0,1.,1,15,15) for i in (0,8,16)}


def test_select_never_shows_a_guess_on_refusal():
    c=fixture()
    c[16]=Decoding(10,.004,1,15,15)
    assert select(c,alpha=.01).value is None
    c[16]=Decoding(10,.0001,2,15,15)
    assert select(c).reason=="tie"
    c[16]=Decoding(10,.0001,1,15,15)
    c[0]=Decoding(0,.0001,1,15,15)
    assert select(c).reason=="tie" and select(c).value is None
    with pytest.raises(ValueError):
        select({0:c[0]})
    with pytest.raises(ValueError):
        select(c,alpha=1.)


@pytest.mark.parametrize("w,v",[(0,None),(8,0),(16,0),(8,42),(16,65535)])
def test_requested_width_and_joint_correction(w,v):
    c=fixture()
    c[w]=Decoding(v or 0,.00031,1,15,15)
    z=select(c)
    assert z.detected and z.bits==w and z.value==v and z.p==3*.00031
    assert not select(c,alpha=.0009).detected


def test_identical_channels_multilingual_retyping():
    r=ProsePayload(Toy(), bytes(range(32)))
    t="Яблоко на дереве! Words and letters, numbers 123, empty. Повтор повтор."
    q=r.candidates(t)
    assert r.candidates("ЯБЛОКО на дереве Words and letters numbers empty Повтор повтор")==q
    a=r.local.detect(t)
    assert q[0].p==float(gammaincc(a["units"],a["s1"]))
    for b in (8,16):
        assert q[b]==r.encoders[b].detect(t)
    assert r.detect('One two').reason=="short"
