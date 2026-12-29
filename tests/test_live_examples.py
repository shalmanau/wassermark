"""Generation and reading in separate sessions, in both languages and both lessons."""
from pathlib import Path
import re
import unicodedata

import pytest

pytest.importorskip("pydantic",minversion="2")

from wassermark.live_examples import Lessons,Examples
from wassermark.live_mark import MarkError
from wassermark.live_tools import Detect,Encode,LiveTools


def endpoint(version=1):
    live=LiveTools.__new__(LiveTools)
    live.lessons=Lessons(bytes([version])*32)
    return live


def test_frozen_sources():
    base=Path(__file__).parents[1]
    for name in ("code.py","answer.py","typed.py","geo_answer.py","studio.py","names.csv","countries.csv"):
        assert (base/"research"/"examples_s69"/name).read_bytes()==(base/"src"/"wassermark"/"examples16"/name).read_bytes()


@pytest.mark.parametrize("topic",["chemistry","geography"])
@pytest.mark.parametrize("fmt,value,raw",[
    ("utf8","hu","6875"),("hex","0000","0000"),("utf8","я","d18f"),
    ("binary","00000000","00"),("decimal","65535","ffff"),("only","",None)])
@pytest.mark.parametrize("public",[False,True])
def test_read_fresh_and_correct_one_omission(topic,fmt,value,raw,public):
    t=endpoint(6)
    receiver=endpoint(5 if public else 6)
    texts=[]
    for lang in ("ru","en"):
        r=t.encode(Encode(profile=topic,format=fmt,value=value,lang=lang,demo=public))
        assert not any(unicodedata.category(c)=="Cf" for c in r["text"])
        assert r["channel"]=="lesson" and r["detected"] and r["profile"]==topic
        assert r["hex"]==raw and 0<r["p"]<=r["nominal"]==.001
        assert r["reader"]==("demo" if public else "lesson")
        typed=" ".join(re.findall(r"[^\W_]+",r["text"].casefold()))
        texts.append(Examples.plan(typed).values)
        for change in (None,r["change"]):
            q=Detect(text=typed if change is None else change["text"],kind="demo" if public else "auto")
            out=receiver.detect(None,q)
            assert out["detected"] and out["profile"]==topic
            assert out["hex"]==raw and out["extra"] is None
            if change:
                assert change["before"] in r["text"] and out["missing"]["ru"] and out["missing"]["en"]
        if not public:
            assert not endpoint(26).detect(None,Detect(text=typed,kind="lesson"))["detected"]
    assert texts[0]==texts[1]


def test_fails_closed():
    t=endpoint()
    for change in (dict(lang="de"),dict(source="Существующий текст."),dict(value="long")):
        with pytest.raises(MarkError):
            t.encode(Encode(**(dict(profile="chemistry",format="utf8",value="hi")|change)))
    a,b=[t.encode(Encode(profile=k,format="only"))["text"] for k in ("geography","chemistry")]
    assert not t.detect(None,Detect(kind="lesson",text=a+" "+b))["detected"]
    with pytest.raises(MarkError):
        t.detect(None,Detect(kind="lesson",text="A"*16001))
