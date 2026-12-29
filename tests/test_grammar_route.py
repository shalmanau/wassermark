"""Public routing costs, serialization, validation and one-word guarantees."""
from itertools import combinations
import numpy as np
import pytest

from wassermark import grammar_structure as gs
from wassermark import grammar_verb as gv


def test_keys_and_rejection():
    key=gs.GrammarKey.fresh()
    assert len(key.to_bytes())==gs.KEY_BYTES==415
    assert gs.GrammarKey.from_bytes(key.to_bytes())==key
    assert gs.GrammarKey.from_bytes(gs.GrammarKey.demo(213).to_bytes())==gs.GrammarKey.demo(213)
    for raw in (b"",None,b"0"*414,b"0"*415,b"0"*416):
        with pytest.raises(ValueError):
            gs.GrammarKey.from_bytes(raw)
    code=gs.Grammar(key)
    assert not code.detect("Under the tree.").detected
    for bits,value in [(True,0),(0,0),(1,0),(8,None),(8,-1),(8,256),(8,False),(16,65536)]:
        with pytest.raises(ValueError):
            code.write(bits,value)
    with pytest.raises(ValueError):
        code.write(lang="de")


@pytest.mark.parametrize("bits,value",[(0,None),(8,0),(8,255),(16,0),(16,65535)])
@pytest.mark.parametrize("lang",["en","ru"])
def test_profile_after_edit(bits,value,lang):
    code=gs.Grammar(gs.GrammarKey.demo(237))
    rng=np.random.default_rng([371,bits,value or 0])
    text=code.write(bits,value,lang=lang,rng=rng)
    assert text
    tokens=gv.ge._WORD.findall(gs.normalize(text))
    def check(words):
        t=" ".join(words)
        obs,paid=gs.public(t)
        assert 0<paid<=.001 and gs.support(t)
        result=code.detect(t)
        assert result==code.read(obs,alpha=paid)
        assert result.p<=paid and (result.detected,result.bits,result.value)==(True,bits,value)
    check(tokens)
    assert gs.public(text,alpha=1e-12)[1]==0.
    replacement=("shop","sale","orange","port","saw","found","after","free","hemisphere")
    for j in range(len(tokens)+1):
        for w in replacement:
            check(tokens[:j]+[w]+tokens[j:])
            if j<len(tokens):
                check(tokens[:j]+[w]+tokens[j+1:])
        if j<len(tokens):
            check(tokens[:j]+tokens[j+1:])
    for p,q in combinations(range(len(tokens)),2):
        check([t for j,t in enumerate(tokens) if j not in (p,q)])


def test_nested_level():
    key=gs.GrammarKey.demo(64)
    code=gs.Grammar(key)
    ids=code._code.word(0,0)
    original=gs.render(ids,"en",0)
    obs=gv.extract(original)
    kept=[w for w in gv.ge._WORD.findall(original) if not any(gv.extract(w)[:2])]
    t=" ".join(kept)
    cheap=gs.public(t)[1]
    full=gs.public(t,alpha=.01)[1]
    assert 0<cheap<.001<full<.01
    assert code.detect(t).detected and code.detect(t).p==cheap
    t2=t.replace(gv.ACTIONS[ids[-1]][0],gv.ACTIONS[(ids[-1]+1)%gv.V][0])
    assert not code.detect(t2).detected
    assert code.detect(t2,alpha=.01).detected and code.detect(t2,alpha=.01).p==full
