from types import SimpleNamespace
import os

import pytest

from wassermark.combined import CombinedReader, CombinedKey
from wassermark.prose_payload import ProseResult
from wassermark.sender_check import SenderCheck, Reading, DeletionAudit
from wassermark.wordcode import words


class Toy:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=list(text.encode()))


def compare(tok, raw):
    reader = CombinedReader(tok, CombinedKey.demo(3643))
    original = reader.prose
    terms = words(raw)
    audit = SenderCheck(reader).audit(raw)
    assert len(audit.edits) == len(terms)
    assert audit.distinct_events < audit.occurrences
    checks = [(raw, audit.original)] + [
        (" ".join(terms[:i]+terms[i+1:]), out)
        for i, out in enumerate(audit.edits)]
    for text, r in checks:
        assert r.combined == reader.evaluate(text)
        assert r.prose == original.detect(text, alpha=.01)
        for alpha in (.001,.01):
            for name, mode in (("R5", reader), ("S5", original)):
                m = mode.detect(text, alpha=alpha)
                pair = (m.bits, m.value) if m.detected else None
                assert r.reported(alpha=alpha, profile=name) == pair
    assert reader.prose is original


@pytest.mark.parametrize("text", [
    "Snow snow snow snow snow snow snow snow",
    "A cat and a CAT. Семь рыжих котов и кот, и ещё кот.",
    "А Б В Г Д Е Ё Ж З И А Б В Г Д",
])
def test_all_lexical_deletions(text):
    compare(Toy(), text)


def test_wrong_number_rejected_and_presence_is_a_distinct_message():
    r207 = Reading(ProseResult(True, 8, 207, .0003, "payload"))
    r249 = Reading(ProseResult(True, 8, 249, .0003, "payload"))
    hit = Reading(ProseResult(True, 0, None, .004, "presence"))
    bad = DeletionAudit(r207, (r249,)*12, 0, 0)
    assert not bad.certifies(8,249,alpha=.01,profile="S5")
    assert not bad.certifies(8,207,alpha=.001,profile="S5")
    good = DeletionAudit(hit, (hit,)*12, 0, 0)
    assert good.certifies(0,None,alpha=.01,profile="S5")
    assert not good.certifies(0,None,alpha=.001,profile="S5")
    with pytest.raises(ValueError):
        good.certifies(8,None,alpha=.01,profile="S5")
    with pytest.raises(ValueError):
        good.certifies(0,None,alpha=.01,profile="R5")


def test_outside_contract():
    c = SenderCheck(CombinedReader(Toy(),CombinedKey.demo(43)).prose)
    for bad in ("one two", "word "*1025, "a"*4098+" test"*8):
        with pytest.raises(ValueError):
            c.audit(bad)
    for b,v in ((0,0), (0,False), (8,256), (8,None), (16,-1), (12,45)):
        with pytest.raises(ValueError):
            c.certifies("a"*8,b,v,alpha=.01,profile="S5")
    assert not c.certifies("this short text",8,249,alpha=.01,profile="S5")


@pytest.mark.skipif("WM_QWEN_TOKENIZER" not in os.environ, reason="external tokenizer not configured")
def test_actual_reader():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.environ["WM_QWEN_TOKENIZER"])
    compare(tok, "Многократно повторяется первый вопрос. Первый вопрос повторяется снова и снова.")
