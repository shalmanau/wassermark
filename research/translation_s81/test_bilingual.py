from collections import Counter
import os
from pathlib import Path
import re

import pytest

torch = pytest.importorskip("torch")
from research.translation_s81.bilingual import allowed, choose, hellinger, pieces, spans, retokenizable
from research.translation_s81.review import grades, draw


def test_distribution_shift():
    anchors = torch.tensor([[1.,0.],[.5,.5]]).sqrt()
    alternate = torch.tensor([[0.,1.],[.5,.5]]).sqrt()
    stacked = torch.stack((anchors, alternate))
    assert hellinger(anchors,stacked).tolist() == [0,1]
    with pytest.raises(ValueError):
        hellinger(anchors,stacked[:,:1])


def test_rule_order_and_boundaries():
    a = dict(b=-1,q=.16,drop=2.,r=.08,new="слово")
    b = dict(b=-1.1,q=.1,drop=.20,r=.50,new="книга")
    c = dict(b=-4.1,new="вход")
    assert [choose([a,b,c], rule) for rule in "BHR"] == [0,1,0]
    assert all(choose([c],rule) is None for rule in "BHR")
    assert not allowed(dict(b=-1,q=.01,drop=.091,r=.11), "R")
    assert allowed(dict(b=-4,q=.025,drop=.1,r=.25), "R")
    assert not allowed(dict(b=-4,q=.025,drop=.1,r=.251), "R")


def test_utf8_positions_and_target_aliases():
    root = os.getenv("WM_OPUS_MODELS")
    if not root:
        pytest.skip("Optional pinned SentencePiece tokenizer")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(Path(root)/"en-ru", local_files_only=True)
    s = "Мы говорим о простом доме."
    matches = list(re.finditer("[а-яё]+", s))
    packed = pieces(tokenizer, s)
    pool = list(spans(tokenizer, s, packed, matches))
    assert [w[0] for w,i,j in pool] == ["говорим", "о", "простом", "доме"]
    w,i,j = pool[-1]
    assert retokenizable(tokenizer,s,packed,w,"городе",i,j) == "Мы говорим о простом городе."
    assert retokenizable(tokenizer,s,packed,w,"дальнем городе",i,j) is None


def test_no_wrong_pair_and_no_visible_method_in_packets():
    d = dict(sentences=["Один.", "Два."])
    q = {str(i):dict(key=str(i),src="Один.",alt=str(i),arms="BHR") for i in range(10)}
    packet, links = draw([(d, None, q)], 1)
    assert Counter(links) == Counter(map(str, range(10)))
    assert links != draw([(d, None, q)], 2)[1]
    for n, item in enumerate(packet[0]["items"], 1):
        assert set(item) == {"src","alt","id"}
        assert item["alt"] == links[n-1]
    assert grades(["x","y"], "1 111\n2 011 why") == {"x":"111","y":"011"}
    for bad in ("1 011", "1 111\n1 111", "2 111", "", "1 1001 reason"):
        with pytest.raises(ValueError):
            grades(["x"], bad)
