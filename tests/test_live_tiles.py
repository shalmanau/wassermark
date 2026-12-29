"""Two independent endpoints, no model, exercises recoverable by a human typist."""
from pathlib import Path
import re
import pytest

pytest.importorskip("pydantic",minversion="2")

from wassermark.live_mark import MarkError
from wassermark.live_tools import Detect,Encode,LiveTools
from wassermark.live_tiles import Drawings,code,differences,panel
from wassermark.panel64 import tasks


def tools(key=12):
    t=LiveTools.__new__(LiveTools)
    t.drawings=Drawings(bytes([key])*32)
    return t


def test_frozen_sources():
    base=Path(__file__).parents[1]
    for name in ("code.py","panel.py","tasks.py","adaptive.py","order.py"):
        assert (base/"research"/"semantic_s64"/name).read_bytes()==(base/"src"/"wassermark"/"panel64"/name).read_bytes()


@pytest.mark.parametrize("profile",["panel","trail"])
@pytest.mark.parametrize("lang",["ru","en"])
@pytest.mark.parametrize("fmt,value,expected",[
    ("utf8","парк","d0bfd0b0d180d0ba"),("utf8","hu","6875"),("hex","00010002","00010002"),
    ("binary","00000000","00"),("decimal","18446744073709551615","ff"*8),("only","",None)])
def test_readback(profile,lang,fmt,value,expected):
    out=tools().encode(Encode(profile=profile,format=fmt,value=value,lang=lang))
    assert out["reader"]=="tiles" and out["detected"]
    assert out["corrections"]==[] and len(out["steps"])==16
    assert 0<out["p"]<=.001
    assert out["bits"]==(0 if expected is None else len(expected)*4)
    for edited in (False,True):
        text=(out["change"] if edited else out)["text"]
        assert all(c.isprintable() for c in text)
        typed="   ".join(re.findall(r"[a-zA-Zа-яА-ЯёЁ]+",text.replace("ё","е"))).upper()
        for kind in ("auto","tiles","studio"):
            result=tools().detect(None,Detect(text=typed,kind=kind))
            assert result["detected"] and result["hex"]==expected
            for field in ("steps","answer","profile","channel","bits"):
                assert result[field]==out[field]
            if edited:
                item,=result["corrections"]
                assert item["role"]==1 and item["op"]=="replace" and item["positions"]==[6]
            else:
                assert not result["corrections"]
        if profile=="panel":
            assert sum(out["answer"]["counts"])==sum(step[0] for step in out["steps"])
        else:
            assert out["answer"]["shortest"]==sum(abs(out["answer"][k]) for k in ("east","north"))


def test_every_position():
    writer,reader=tools(),tools()
    out=writer.encode(Encode(profile="panel",format="hex",value="0000000000000000"))
    text=out["text"]
    for token in tasks.TOKEN.finditer(text):
        for other in ("", "новый", "пять", "жёлтые", "круги"):
            edited=text[:token.start()]+other+text[token.end():]
            ans=reader.detect(None,Detect(text=edited))
            assert ans["detected"] and ans["hex"]=="00"*8
    for hit in panel.find(text):
        edited=text[:hit.start]+"two "+text[hit.start:]
        ans=reader.detect(None,Detect(text=edited))
        assert ans["detected"] and ans["hex"]=="00"*8


def test_keys_and_no_old_answer_leaked():
    req=Encode(profile="panel",format="utf8",value="hu")
    out=tools().encode(req)
    other=tools(13).detect(None,Detect(text=out["text"]))
    assert not other["detected"] and other["hex"] is None and "steps" not in other
    public=tools().encode(req.model_copy(update={"demo":True}))
    assert public["reader"]=="demo" and public["text"]!=out["text"]
    assert not tools().detect(None,Detect(text=public["text"]))["detected"]
    assert tools(14).detect(None,Detect(text=public["text"],kind="demo"))["hex"]=="6875"
    assert not tools().detect(None,Detect(text="Вчера была гроза.",kind="tiles"))["detected"]


def test_conflicting_input_and_lengths():
    req=Encode(profile="panel",format="only")
    for extra in (dict(source="Лишняя строка."),dict(lang="de"),dict(format="hex",value="af"*9)):
        with pytest.raises(MarkError):
            tools().encode(req.model_copy(update=extra))
    with pytest.raises(MarkError):
        tools().detect(None,Detect(text="а"*16001,kind="tiles"))
    assert differences(((0,)*2+(1,)*13,)+((1,)*16,)*2,
                       ((0,)*3+(1,)*13,)+((1,)*16,)*2)==[
        dict(role=0,op="supply",positions=[0,1,2],before=None,after=0)]
    assert code.PRICE<.001


@pytest.mark.parametrize("profile",["panel","trail"])
@pytest.mark.parametrize("lang",["ru","en"])
@pytest.mark.parametrize("role,foreign",[(0,"three пять"),(1,"yellow зелёный"),(2,"star юг")])
@pytest.mark.parametrize("demo",[True,False])
def test_two_dropped_or_two_extra_words(profile,lang,role,foreign,demo):
    req=Encode(profile=profile,lang=lang,format="hex",value="0000000000000001",demo=demo)
    out=tools().encode(req)
    text=out["text"]
    seen=[hit for hit in panel.find(text) if hit.role==role]
    shorter=text
    for hit in (seen[-2],seen[3]):
        shorter=shorter[:hit.start]+shorter[hit.end:]
    for variant in (shorter,foreign+" "+text):
        for kind in (("demo",) if demo else ("auto","studio","tiles")):
            ans=tools().detect(None,Detect(text=variant,kind=kind))
            assert ans["hex"]==req.value and ans["steps"]==out["steps"]
            assert 0<ans["p"]<=.001 and ans["profile"]==profile
            assert sum(x.get("count",1) for x in ans["corrections"])==2
            assert all(x["role"]==role for x in ans["corrections"])


def test_too_many_and_ambiguous():
    assert not tools().detect(None,Detect(kind="tiles",text="three "*30))["detected"]
    ambiguous=differences(((0,)*14,)+((1,)*16,)*2,((0,)*16,)+((1,)*16,)*2)
    assert ambiguous==[dict(role=0,op="gaps",positions=[],ways=120,missing=True,count=2)]
