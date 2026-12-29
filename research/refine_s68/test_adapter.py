"""Portable adapter compared with the batch calculation, including repetitions."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from wassermark.lexical_pivot import Lexicon, Reader as Ordinary, sample_key
from wassermark.pivot_sampling import Writer as Standard
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import tail
from wassermark.wordcode import MIN_WORDS, words
from .adapter import Reader, Writer, Table, load_common
from .edits import envelope, needed, relabel
from .graphs import SIGNATURES

KEY = np.random.default_rng([8,634781]).bytes(32)


def test_packed_frequency_list(tmp_path):
    for lang in ("ru", "en"):
        labels = load_common(lang)
        data = json.dumps(sorted(labels),ensure_ascii=False).encode()
        assert hashlib.sha256(data).hexdigest() == SIGNATURES[lang]
        assert all(words(w)==[w] and type(h) is int and 0<=h<151643 for w,h in labels)
    with pytest.raises(ValueError):
        load_common("fr")
    f = tmp_path / "list.json"
    f.write_text("{}")
    with pytest.raises(ValueError):
        load_common("en",f)


def test_linear_matches_exhaustive():
    rng = np.random.default_rng(6865)
    symbols = ["a","b","b","c","d","d","e"]
    heads = {"a":1,"b":1,"c":1,"d":5,"e":5}
    keys = [(a,h) for a in heads for h in (1,5)]
    for j in range(120):
        common = set(keys[:j % 11])
        text = rng.choice(symbols,size=j%27).tolist()
        ids = [heads[t] for t in text]
        seq = list(zip(text,ids,strict=True))
        value = sample_key(rng.bytes(32))
        table = Table(text,ids,common,value)
        lookup = {k:np.array([value(k)]) for k in needed(seq,"split",common)}
        baseline = envelope(seq,"split",common,lookup,1)
        got = table.certificate()
        assert table.n == next(iter(baseline["clean"]))
        for kind,name in (("sub","substitution"),("del","deletion"),("ins","insertion"),("clean","clean")):
            expected = max(tail(n,int(s[0])) for n,s in baseline[kind].items())
            if len(text)<MIN_WORDS or (kind=="del" and len(text)==MIN_WORDS):
                expected = 1.
            assert expected == getattr(got,name)


@pytest.fixture(scope="module")
def tok():
    path = os.environ.get("WM_TOKENIZER")
    if not path or not Path(path).exists():
        pytest.skip("set WM_TOKENIZER to the pinned Qwen3 .6B tokenizer")
    return vocabulary(path)


def test_writer_reader(tok):
    examples = {"ru":"Сначала он работал в школе. Потом он вернулся в свой родной город.",
                "en":"In the last year she moved to a place by the river."}
    lex = Lexicon(tok)
    for lang,text in examples.items():
        common = load_common(lang)
        reader = Reader(lex,KEY,common)
        writer = Writer(tok,KEY,314,common)
        original = Standard(tok,KEY,314)
        unmodified = Writer(tok,KEY,314,set())
        ids = tok.encode(text,add_special_tokens=False).ids
        changes = 0
        for i in range(len(ids)):
            prefix = ids[:i]
            options = ids[i:i+4]
            old = original.project.project(prefix,options)[2]
            expected = relabel(old,words(tok.decode(prefix,skip_special_tokens=False)),"split",common)
            got = writer.labels(prefix,options)
            assert got == expected
            changes += int(old!=got)
            p = np.ones(len(options))/len(options)
            assert original.draw(prefix,options,p) == unmodified.draw(prefix,options,p)
            assert 0 <= writer.draw(prefix,options,p) < len(options)
        assert changes > 0
        assert writer.draw(None,[ids[0]],np.array([1.])) == 0
        assert writer.draw([151643],[ids[0]],np.array([1.])) == 0
        assert writer.off_prefix == 2
        assert Reader(lex,KEY,set()).certify(text) == Ordinary(lex,KEY,mode="H").certify(text)
        result = reader.certify(text)
        assert result.clean == Reader(tok,KEY,common).detect("  ".join(words(text)).upper())
        normalized = words(text)
        assert result.deletion == max(result.clean,max(reader.detect(" ".join(normalized[:j]+normalized[j+1:]))
                                                      for j in range(len(normalized))))
