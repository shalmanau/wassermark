"""These synthetic variations test algebra, never the linguistic editor."""
from itertools import product

import pytest

from wassermark.meaning_text import (
    BITS, CHECK, Decoded, Edit, MASK, SEED, _Profile, _pieces, apply,
    check_width, decode, encode, estimate, words, width_for,
)


def lattice(n=25):
    text = " ".join(f"Писатель номер {i} описывает дома рядом с парком." for i in range(n))
    edits = []
    for src, dst in [("Писатель","Автор"),("описывает","изображает"),("рядом с","возле")]:
        import re
        for match in re.finditer(src,text):
            edits.append(Edit(*match.span(),dst))
    return text, edits


@pytest.mark.parametrize('n', [1,2,3,7,8,9,16,63,64,65,123])
def test_all_group_errors_have_distinct_decodable_labels(n):
    p = _Profile(_pieces("А. "*n), True, SEED)
    assert p.label_bits <= p.check
    assert (1+n*MASK) * 2**CHECK <= 1 << check_width(n, True)
    labels = set()
    clean = 1234567 << p.check
    for i,d in product(range(n),range(1,1<<BITS)):
        error = p._symbol(i,d)
        assert p._repair(clean^error) == (clean,True)
        labels.add(error % (1<<p.label_bits))
    assert len(labels)==n*MASK
    assert p._repair(clean)==(clean,False)
    assert p._repair(clean^(1<<BITS))[0] is None


@pytest.mark.parametrize('safe',[True,False])
def test_links_compose_on_disjoint_edits(safe):
    text, alternatives = lattice(4)
    p = _Profile(_pieces(text),safe,SEED)
    value = p.value()
    for e in alternatives:
        value ^= p.delta(e)[2]
    written = apply(text,alternatives)
    assert value == _Profile(_pieces(written),safe,SEED).value()


@pytest.mark.parametrize('safe',[True,False])
def test_non_words_not_an_alphabet(safe):
    a = "Зелёный\n  город, рядом с озером. Время года."
    b = "ЗЕЛЕНЫЙ город рядом с   озером! время ГОДА."
    profile = _Profile(_pieces(a),safe,SEED)
    assert words(a)==words(b)
    assert profile.value()==_Profile(_pieces(b),safe,SEED).value()
    assert profile.delta(Edit(0,7,'зеленыЙ')) is None
    assert profile.delta(Edit(0,7,'зелёный.')) is None
    assert profile.delta(Edit(1,7,'город')) is None
    assert profile.delta(Edit(0,len(a)-1,'город')) is None
    assert profile.delta(Edit(0,7,'  ')) is None
    assert decode('') is None
    with pytest.raises(ValueError):
        apply(a,[Edit(0,7,'Зимний'),Edit(3,10,'Новый')])


@pytest.mark.parametrize('safe',[True,False])
@pytest.mark.parametrize('message',['3','h','Я','hu'])
def test_output_only(safe,message):
    text, edits = lattice(27)
    assert estimate(text,edits) >= 70
    packet = encode(text,message,edits,protect=safe)
    assert packet is not None
    assert packet.width==width_for(message,27,safe)
    assert packet.text!=text
    assert decode(packet.text)==Decoded(message,safe)
    assert decode(packet.text.upper().replace(" "," \n "))==Decoded(message,safe)
    if safe:
        for i in range(27):
            sentences = packet.text.split(". ")
            sentences[i] = 'Другая фраза с произвольным числом слов'
            read = decode('. '.join(sentences))
            assert read is not None and read.message==message and read.protected
    assert encode(text,message,edits[:6]) is None


def test_reject_invalid_messages():
    text, edits = lattice()
    for message in ('',' ','\x00','\u200b','a'*97):
        assert encode(text,message,edits) is None


def test_neighbouring_full_sentences_only_share_a_link_in_compact_mode():
    text="Светает рано. Вечереет поздно."
    p=_pieces(text)
    split=text.index(". ")
    a=Edit(0,split,'Рано светает')
    b=Edit(split+2,len(text)-1,'Поздно вечереет')
    for safe in (True,False):
        profile=_Profile(p,safe,SEED)
        left=profile.delta(a)
        right=profile.delta(b)
        assert bool(left[1]<=right[0]) is safe
        if safe:
            new=_Profile(_pieces(apply(text,[a,b])),safe,SEED)
            assert profile.value()^left[2]^right[2]==new.value()


def test_boundary_edit_requires_real_words_and_compact_profile():
    s='Пошёл дождь. Стало холодно.'
    start=s.index('дождь')
    end=s.index('Стало')+len('Стало')
    p=_pieces(s)
    profile=_Profile(p,False,SEED)
    assert profile.delta(Edit(start,end,'дождь, стало',kind='fusion-join')) is None
    proposal=Edit(start,end,'дождь, и стало',kind='fusion-join')
    assert _Profile(p,True,SEED).delta(proposal) is None
    assert profile.delta(Edit(start,end,'дождь, и стало')) is None
    t=apply(s,[proposal])
    other=_Profile(_pieces(t),False,SEED)
    delta=profile.delta(proposal)[2]
    assert profile.value()^delta==other.value()
    rev=Edit(start,start+len(proposal.text),s[start:end],kind='fusion-split')
    assert apply(t,[rev])==s
    assert other.delta(rev)[2]==delta
    assert _Profile(_pieces(t),True,SEED).delta(rev) is None
