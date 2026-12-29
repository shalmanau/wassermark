"""Finite exact checks and a Russian editorial round trip, with no user input."""
from itertools import product
from math import prod
import random

import pytest

from wassermark import prose_codec as pc
from wassermark import prose_variants as pv
from wassermark.live_mark import MarkError

KEY = bytes(range(32))


def test_catalogue_is_disjoint_and_keeps_raw_width():
    total = sum(1<<(8*b) for b in range(9))
    assert pc._BOOK[-1].end==total
    assert pc._payload(0) is None
    assert pc._index(None)==0
    assert pc._CORE==966
    assert pc._index(b"hu")<pc._CORE
    assert pc._index(b"\0\0")!=pc._index(b"\0")
    assert pc._index("ён".encode())!=pc._index("ен".encode())
    rng = random.Random(4809)
    for b in pc._BOOK:
        for index in {b.start, b.end-1, *[rng.randrange(b.start,b.end) for _ in range(50)]}:
            assert pc._index(pc._payload(index))==index
    for width in range(1,9):
        for raw in [bytes(width), bytes([255])*width, *[rng.randbytes(width) for _ in range(80)]]:
            assert pc._payload(pc._index(raw))==raw
    for raw in (b"",b"123456789",0,True,"abc"):
        with pytest.raises(MarkError):
            pc._index(raw)


def edits(row,bases):
    yield row
    for i,r in enumerate(bases):
        for new in range(r):
            if new!=row[i]:
                yield row[:i]+(new,)+row[i+1:]


@pytest.mark.parametrize("bases",[(2,3,2,4,3),(4,7,5),(2,)*7])
def test_mixed_syndrome_decoding_and_minimum_edit_distance(bases):
    layer = pc._Layer(bases,pc._columns(bases))
    direct = pc._Layer(bases)
    all_words = tuple(product(*(range(r) for r in bases)))
    centers = [word for word in all_words if layer.recover(word) is not None
               and not layer.recover(word)[1]]
    assert len(centers)==layer.count
    for i,c in enumerate(centers):
        for word in edits(c,bases):
            assert layer.recover(word)==(i,int(word!=c))
    rng = random.Random(491)
    for tab,words in ((layer,centers),(direct,all_words)):
        for _ in range(80):
            x = rng.choice(all_words)
            a,b = sorted(rng.sample(range(len(words)+1),2))
            best = min((sum(t!=v for t,v in zip(x,y)),y) for y in words[a:b])
            assert tab.nearest(x,a,b)==best[1]


def test_test_price_counts_exact_and_corrected_words_once():
    for bases in ((2,)*10,(2,3,5,4,7),(3,3,6,6,3,4)):
        for alpha in (.001,.1,.2):
            p = pc._plan(bases,alpha)
            hits = 0
            counts = {}
            for row in product(*(range(r) for r in bases)):
                hit = p.decode(row)
                if hit is None:
                    continue
                i,protected,changed = hit
                assert protected==(i<p.a.messages)
                if changed:
                    assert protected
                counts[i] = counts.get(i,0)+1
                hits += 1
            assert hits==p.used==p.a.volume*p.ball+p.b.volume
            assert len(counts)==p.total
            assert hits/prod(bases)<=p.price<=alpha


def synthetic(monkeypatch,bases):
    """Use a simple independent reversible inventory solely for exact checks."""
    def collect(text):
        assert len(text)==len(bases)
        return [pv.Slot(i,i+1,tuple(chr(97+j) for j in range(r)),"sample",ord(c)-97)
                for i,(r,c) in enumerate(zip(bases,text))]
    def apply(text,choices):
        return "".join(chr(97+x) for x in choices)
    monkeypatch.setattr(pv,"collect",collect)
    monkeypatch.setattr(pv,"apply",apply)
    return "a"*len(bases)


@pytest.mark.parametrize("n,raw,protected",[
    (9,None,None),(10,None,False),(19,b"hu",None),(20,b"hu",False),(24,b"hu",False),
    (25,b"hu",True),(27,b"\0\0",False),(31,b"\x00\x80",True),(81,b"\xff"*8,True),
    (81,bytes(8),True),(81,"парк".encode(),True),(104,b"\x00abc\x00",True),
])
def test_explicit_capacity_and_all_one_slot_changes(monkeypatch,n,raw,protected):
    text = synthetic(monkeypatch,(2,)*n)
    writer,reader = pc.ProseCodec(KEY),pc.ProseCodec(KEY)
    assert writer.capacity(text)["bits"]==n
    assert writer.can_embed(text,raw)==(protected is not None)
    if protected is None:
        with pytest.raises(MarkError):
            writer.write(text,raw)
        return
    hit = writer.write(text,raw)
    assert hit["changed"]==sum(a!=b for a,b in zip(text,hit["text"]))
    assert hit["protected"]==protected
    assert reader.cost(text)==hit["p"]==pc.ProseCodec(bytes(32)).cost(text)
    assert hit["hex"]==(raw.hex() if raw is not None else None)
    assert hit["bits"]==len(raw or b"")*8
    assert not reader.read(hit["text"])["corrected"]
    if protected:
        for i in range(n):
            new = hit["text"][:i]+("a" if hit["text"][i]=="b" else "b")+hit["text"][i+1:]
            got = reader.read(new)
            assert got["detected"] and got["corrected"] and got["hex"]==hit["hex"]


@pytest.mark.parametrize("kind,raw,bits",[
    ("latin2",b"hu",10),("russian2","ёж".encode(),11),("bytes2",b"\x00\x01",16),
    ("bytes8",bytes(8),64),("latin8",b"abcdefgh",38),
])
def test_explicit_agreement_never_claims_detection(monkeypatch,kind,raw,bits):
    codec = pc.ProseCodec(KEY)
    text = synthetic(monkeypatch,(2,)*(bits-1))
    assert not codec.can_embed_known(text,raw,kind)
    assert not codec.read_known(text,kind)["decoded"]
    with pytest.raises(MarkError):
        codec.write_known(text,raw,kind)
    for n in (bits,bits+8):
        text = synthetic(monkeypatch,(2,)*n)
        assert codec.can_embed_known(text,raw,kind)
        hit = codec.write_known(text,raw,kind)
        assert not hit["detected"] and hit["decoded"] and hit["p"] is None
        assert hit["hex"]==raw.hex() and hit["protected"]==(n>bits)
        if hit["protected"]:
            for i,c in enumerate(hit["text"]):
                new = hit["text"][:i]+("a" if c=="b" else "b")+hit["text"][i+1:]
                restored = codec.read_known(new,kind)
                assert restored["corrected"] and restored["hex"]==raw.hex()


def test_refuse_ambiguous_round_trip_and_impossible_inputs(monkeypatch):
    codec = pc.ProseCodec(KEY)
    assert not codec.read("На столе лежит яблоко.")["detected"]
    assert not codec.can_embed("",None)
    with pytest.raises(MarkError):
        codec.write("Яблоко",b"hi")
    for value in (None,12,"x"*24001):
        with pytest.raises(MarkError):
            codec.read(value)
    with pytest.raises(MarkError):
        pc.ProseCodec(KEY,alpha=0)
    for bad in ("Latin2","latin0","russian5","bytes9",None,""):
        with pytest.raises(MarkError):
            codec.read_known("",bad)
    text = synthetic(monkeypatch,(2,)*40)
    for data in (b"Hi",b"h",b"42",None):
        with pytest.raises(MarkError):
            codec.write_known(text,data,"latin2")
    monkeypatch.setattr(pv,"apply",lambda t,c:t)
    with pytest.raises(MarkError,match="разбор|набор"):
        codec.write(text,b"hi")


def test_fictional_biography_reparsed_without_the_original():
    # A positive control rich in available alternatives. Not a natural corpus.
    source = (
        "Ирина Белова родилась в семье учителей. В детстве она увлеклась рисованием "
        "и начала собирать старые открытки. После окончания школы Ирина переехала "
        "в Москву и продолжила учёбу в художественном училище. В 2001 году она "
        "окончила училище и вернулась домой. Первые три года Ирина работала в школе, "
        "где преподавала рисование и руководила кружком для младших классов. "
        "В 2005 году она начала работать в музее. Вскоре Ирина участвовала в организации "
        "выставки о городских ремёслах. Позже она опубликовала в журнале статью о местной "
        "керамике. В 2010 году Ирина уехала за границу и продолжила обучение в мастерской "
        "реставратора. По возвращении она снова работала в музее и начала вести занятия "
        "для студентов. В 2018 году вышла в свет её первая книга о фарфоре. "
        "Сейчас Ирина живёт рядом с парком и работает над новым альбомом."
    )
    hit = pc.ProseCodec(KEY).write(source,b"hu")
    assert hit["protected"] and hit["utf8"]=="hu"
    slots = pv.collect(hit["text"])
    reader = pc.ProseCodec(KEY)
    for i,slot in enumerate(slots):
        choices = [s.current for s in slots]
        choices[i] = (slot.current+1)%len(slot.variants)
        got = reader.read(pv.apply(hit["text"],choices))
        assert got["detected"] and got["corrected"] and got["utf8"]=="hu"
