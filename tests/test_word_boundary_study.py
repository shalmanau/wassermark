import os
from pathlib import Path
import pytest
pytest.importorskip("torch")
from research.word_boundary.score import Readers,analyze,variations,KEYS,ARMS
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words


@pytest.mark.parametrize('t',[
    'Как, тогда, проверить задуманное слово без подсказки схемы?',
    "One file, two folders! Are they really different?","actually","Я",""])
def test_middle_word(t):
    for lang in ('ru','en'):
        edits=variations(t,lang=lang)
        seq=words(t)
        assert words(edits["clean"])==words(edits["retype"])==seq
        if seq:
            assert len(words(edits["replace"]))==len(seq)
            assert len(words(edits["delete"]))==len(seq)-1
            assert len(words(edits["insert"]))==len(seq)+1


def test_identical_rows_do_not_create_advantage():
    name=os.environ.get("WM_TOKENIZER")
    if not name or not Path(name).exists():
        pytest.skip("Set WM_TOKENIZER to the pinned public vocabulary")
    tok=vocabulary(name)
    reader=Readers(tok,KEYS[0],lang="en")
    text="A copy in another folder can still be lost with the same drive."
    scores={a:reader.read(text,reader.ids(text),a) for a in ARMS}
    assert scores["plain"]["kgw"]["clean"]==scores["kgw"]["kgw"]["clean"]
    assert scores["plain"]["rim1"]["clean"]==scores["tracks"]["rim1"]["clean"]
    records=[dict(arm=a,source=i,key=KEYS[0],tokens=10,grade="11",capped=False,
                  words=9,seconds=1.,sampler=.1,scores=scores[a]) for i in range(12) for a in ARMS]
    for cal,n in ((True,1),(False,2)):
        result=analyze(records,calibrate=cal,models=n)
        assert ("calibrated" in result["0.01"])==cal
        assert result["plain"]["quality"]==12
        for rule in ("rim1","rim3","kgw","clockmark"):
            block=result["0.01"][rule]
            assert block["clean"]==block["false"]["clean"]
            assert block["all"]<=block["clean"]
