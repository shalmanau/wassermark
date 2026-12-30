"""Attestation, adjunct boundaries and parser alignment in S116."""
from collections import Counter
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import re

import pytest

from wassermark import meaning_linearize as ml
from wassermark.meaning_syntax import SyntaxEdit, _Node


def phrase():
    return (
        _Node("В", "в", "ADP", "_", 1, "case"),
        _Node("парке", "парк", "NOUN", "Case=Loc|Number=Sing", 3, "obl"),
        _Node("дети", "ребёнок", "NOUN", "Case=Nom|Number=Plur", 3, "nsubj"),
        _Node("читали", "читать", "VERB", "Number=Plur|Tense=Past|VerbForm=Fin", -1, "root"),
        _Node("книги", "книга", "NOUN", "Case=Acc|Number=Plur", 3, "obj"),
        _Node(".", ".", "PUNCT", "_", 3, "punct"),
    )


def changed(tree):
    order = (2, 0, 1, 3, 4, 5)
    return tuple(replace(tree[i], word=tree[i].word.lower() if j else tree[i].word.capitalize(),
                         head=order.index(tree[i].head) if tree[i].head >= 0 else -1)
                 for j,i in enumerate(order))


class MemoryParser:
    def __init__(self, *trees):
        self.by_words = {tuple(n.word for n in tree):tree for tree in trees}

    def parse(self, words):
        return self.by_words.get(words, ())


def tables(count=8):
    result = [Counter() for _ in range(6)]
    for _ in range(8):
        ml._observe(result,phrase())
    for _ in range(count):
        ml._observe(result,changed(phrase()))
    return result


def profile(path, values):
    path.write_bytes(gzip.compress(json.dumps({"version":ml._VERSION, "tables":values}).encode()))
    return path


def test_training_counts_are_anonymous_and_directional():
    data = tables(6)
    assert data[0]["V|obl|nsubj"] == 8
    assert data[0]["V|nsubj|obl"] == 6
    assert data[3]["V|obl|nsubj|H"] == 8
    assert data[4]["V|nsubj|obl|H|obj"] == 6
    assert not re.search(r"парке|дети|читали|книги",json.dumps(data,ensure_ascii=False))
    tree = phrase()
    fan, bounds = ml._topology(tree)
    h, row = next(ml._windows(tree,fan,bounds))
    kinds = ml._head(tree[h])
    assert ml._preference(tables(4),kinds,*row[:2]) is None
    support, chance = ml._preference(data,kinds,*row[:2])
    assert support == 6 and 0 < chance < .5


def test_cycles_and_discontinuous_groups_cannot_be_units():
    tree = phrase()
    cyclic = (tree[0],replace(tree[1],head=0),*tree[2:])
    _, bounds = ml._topology(cyclic)
    assert bounds[0] is None and bounds[1] is None
    split = (replace(tree[0],head=2),*tree[1:])
    _, bounds = ml._topology(split)
    assert bounds[2] is None


def test_profile_and_fronted_contract(monkeypatch, tmp_path):
    src = phrase()
    parser = MemoryParser(src,changed(src))
    monkeypatch.setattr(ml,"_load",lambda *a:parser)
    monkeypatch.setattr(ml,"_load_alternative",lambda *a:parser)
    data = profile(tmp_path/"orders.gz",tables())
    text = "В парке дети читали книги."
    expected = "Дети в парке читали книги."
    broad = ml.linearizations(text,model_dir=tmp_path,profile_path=data)
    strict = ml.fronted_edits(text,model_dir=tmp_path,slovnet_dir=tmp_path)
    for result in (broad,strict):
        assert len(result)==1 and isinstance(result[0],SyntaxEdit)
        assert result[0].text == expected and result[0].cost > 0
    assert strict[0].kind == "linear-initial-prepositional"
    assert broad[0].kind == "linear-sibling"


def test_repeated_analysis_is_mandatory(monkeypatch,tmp_path):
    parser = MemoryParser(phrase())
    monkeypatch.delenv("WASSERMARK_SLOVNET",raising=False)
    monkeypatch.setattr(ml,"_load",lambda *a:parser)
    assert ml.fronted_edits("В парке дети читали книги.",model_dir=tmp_path) == ()


@pytest.mark.parametrize(("i","change"),[
    (0,{"head":4}),(0,{"rel":"obj"}),(0,{"feats":"Case=Acc|Number=Plur"}),
    (1,{"head":0}),(2,{"rel":"nmod"}),(3,{"feats":"VerbForm=Inf"}),
    (4,{"head":0}),
])
def test_changed_governors_or_argument_boundaries_fail(i, change):
    src = phrase()
    moved = list(changed(src))
    moved[i] = replace(moved[i],**change)
    found,stats = ml._fronted_search("В парке дети читали книги.","ru",None,MemoryParser(src,tuple(moved)))
    assert not found and stats["parsed"] == 1


def test_cutting_a_personal_name_is_rejected():
    tree = list(phrase())
    tree[1] = replace(tree[1],word="Иван")
    tree[2] = replace(tree[2],word="Петров")
    assert not ml._unbroken_frame(tree,0,ml._Unit(2,2,3,"nsubj","",""),3)


def test_comitative_agents_and_repeated_conjunctions_are_not_separable():
    subject = ml._Unit(2,2,3,"nsubj","","")
    tree = list(phrase())
    tree.insert(3,_Node("с","с","ADP","_",4,"case"))
    assert not ml._unbroken_frame(tree,0,subject,4)
    tree = list(phrase())
    tree[2] = replace(tree[2],feats="Case=Nom|Number=Sing")
    assert not ml._unbroken_frame(tree,0,subject,3)
    tree = list(phrase())
    tree[:2] = [replace(tree[0],word="И"),replace(tree[0],word="и")]
    assert not ml._unbroken_frame(tree,2,subject,3)


def test_contiguous_auxiliary_chain_stays_together():
    tree = phrase()
    units = (ml._Unit(1,1,2,"aux","aux","aux"),ml._Unit(2,2,3,"H","H","H"))
    assert ml._complex(tree,units) == (ml._Unit(2,1,3,"H","H","H"),)


@pytest.mark.parametrize("text",[
    "", "Кратко.", "В городе дети гуляли?", "В парке дети играли. Они вернулись.",
    "В парке «дети читали.", "В (школе] дети читали.", "В парке дети\nчитали.",
    "В школе дети открыли https://example.com/.", "В парке дети " + "играли "*101 + "летом.",
])
def test_exclusions_precede_model_loading(monkeypatch,text):
    monkeypatch.delenv("WASSERMARK_UDPIPE",raising=False)
    monkeypatch.delenv("WASSERMARK_SLOVNET",raising=False)
    assert ml.fronted_edits(text) == ()
    assert ml.linearizations(text) == ()


def test_failed_model_and_profile_loading(monkeypatch,tmp_path):
    monkeypatch.delenv("WASSERMARK_UDPIPE",raising=False)
    monkeypatch.delenv("WASSERMARK_SLOVNET",raising=False)
    monkeypatch.delenv("WASSERMARK_ORDER",raising=False)
    text = "В парке дети читали книги."
    for fn in (ml.fronted_edits,ml.linearizations):
        assert fn("They returned to school.","en") == ()
        with pytest.raises(ValueError):
            fn(text,"de")
        with pytest.raises(RuntimeError,match="WASSERMARK_UDPIPE"):
            fn(text)
    with pytest.raises(FileNotFoundError):
        ml.linearizations(text,model_dir=tmp_path)
    with pytest.raises(ValueError,match="Invalid order profile"):
        ml._load_profile(profile(tmp_path/"bad.gz",[]))
    with pytest.raises(ValueError,match="Different model file"):
        ml._checked(tmp_path/"bad.gz","wrong")


@pytest.mark.skipif(not os.getenv("WASSERMARK_UDPIPE"),reason="optional UDPipe model")
def test_local_initial_frame():
    text = "В парке дети читали книги."
    assert "Дети в парке читали книги." in {e.text for e in ml.fronted_edits(text)}


@pytest.mark.skipif(not os.getenv("WASSERMARK_ORDER"),reason="optional order profile")
def test_local_order_preserves_verbatim_quotation_and_numbers():
    text = "В 2020 году ученики прочитали рассказ «Два года» и написали 24 отзыва."
    result = ml.linearizations(text)
    assert result == tuple(sorted(result,key=lambda r:(r.cost,r.text)))
    assert len(result) <= 32
    for edit in result:
        assert "«Два года»" in edit.text
        assert re.findall(r"\d+",edit.text) == ["2020","24"]
        assert Counter(re.findall(r"\w+",text.casefold())) == Counter(re.findall(r"\w+",edit.text.casefold()))


@pytest.mark.skipif(not os.getenv("WASSERMARK_SLOVNET"),reason="optional SlovNet model")
def test_alternative_parser_operates_without_others(monkeypatch):
    folder = Path(os.environ["WASSERMARK_SLOVNET"])
    monkeypatch.delenv("WASSERMARK_UDPIPE",raising=False)
    # In the moved order SlovNet attaches «в парке» to «дети» (nmod).
    # Suppress the variant even though UDPipe sees no attachment change.
    assert ml.fronted_edits("В парке дети читали книги.",slovnet_dir=folder) == ()
    result = ml.fronted_edits("Вчера дети гуляли в саду.",slovnet_dir=folder)
    assert "Дети вчера гуляли в саду." in {x.text for x in result}
