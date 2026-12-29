"""R9c regression contracts. All keys here are public test keys."""
import pytest

from wassermark import cities as c, geo_fuzzy
from wassermark.daylight_reader import CautiousReader, DaylightKey, reserve_request
from wassermark.fuzzy_reader import FuzzyReader, FuzzyScores


def test_legacy_and_fixed_route(monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError("Must not test approximate spelling on this route")
    monkeypatch.setattr(geo_fuzzy,"pool",forbidden)
    key=DaylightKey.demo(634617)
    a,b=CautiousReader(None,key),FuzzyReader(None,key)
    with pytest.raises(ValueError,match="tokenizer"):
        b.detect("A human sentence without a structural signal.")
    with pytest.raises(TypeError):
        b.detect(None)
    bodies=[a.events.write(b"eight!!!",lang="ru"),"Sun "+a.events.write(b"example",lang="en")]
    for lang in c.LANGS:
        bodies.extend([a.cities.write(lang=lang),a.cities.write(16,87,lang=lang)])
    for text in bodies:
        assert b.detect(text)==a.detect(text)
        assert b.detect(text).detected
    wrong=c.render([0,2,48,50],"en")
    assert reserve_request(wrong)[1]>0
    assert b.detect(wrong)==a.detect(wrong)
    assert not b.detect(wrong).detected


def test_one_exact_plus_topic_routes_to_list_without_fallback():
    r=FuzzyReader(None,DaylightKey.demo(634617))
    ids=r.cities.encode(16,56000)
    names=[c.vocabulary()[0][j]["names"][0] for j in ids]
    text=r.cities.write(16,56000,lang="en")
    for term in names[:3]:
        text=text.replace(term,"town",1)
    assert reserve_request(text)==(frozenset(ids[-1:]),0.)
    assert isinstance(r.evaluate(text),FuzzyScores)
    assert not r.detect(text,alpha=.01).detected
    with pytest.raises(ValueError,match="tokenizer"):
        r.detect("Sun June "+names[-1])


def test_translated_example_agrees_with_specialized_reader():
    from research.geo_fuzzy.blind import load
    from research.geo_fuzzy.tasks import HERE,cases
    _,outputs=load(HERE)
    row=65
    text=outputs[row]["text"]
    seed=cases()[row//2]["key"]
    reader=FuzzyReader(None,DaylightKey.demo(seed))
    expected=geo_fuzzy.FuzzyReader(reader.cities).detect(text)
    assert expected.detected and expected.bits==16
    assert not CautiousReader(None,DaylightKey.demo(seed)).detect(text).detected
    for t in (text,"    ".join(c.TOKENS.findall(text)).upper()):
        scores=reader.evaluate(t)
        assert isinstance(scores,FuzzyScores)
        hit=scores.decide(.001)
        assert hit.detected and hit.bits==expected.bits and hit.value==expected.value
        assert hit.p==expected.p and hit.channels==("daylight",)


def test_larger_level_can_produce_a_conflict():
    a,b=(c.CityResult(True,8,x,p,"approximate",4,3) for x,p in ((3,.0009),(4,.009)))
    z=FuzzyScores((a,b))
    assert z.decide(.001).value==3
    assert not z.decide(.01).detected and z.decide(.01).reason=="conflict"
    assert FuzzyScores((b,)).decide(.01).value==4
    assert not FuzzyScores((b,)).decide(.001).detected
    assert not FuzzyScores(()).decide(.01).detected
    with pytest.raises(ValueError):
        z.decide(.1)
    with pytest.raises(ValueError):
        z.decide(rule="equal")
