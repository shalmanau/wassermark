"""Check the first-occurrence adapter against exhaustive S68 simulation."""
import itertools
import os
from pathlib import Path

import numpy as np
import pytest

from wassermark.lexical_pivot import Lexicon, Reader as Ordinary, sample_key
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import tail
from wassermark.wordcode import MIN_WORDS, words

from .adapter import load_common
from .edits import envelope, needed
from .first import Reader, Table


def test_certificate_equals_authoritative_replay():
    rng = np.random.default_rng(7356)
    heads = dict(a=1,b=1,c=2,d=2,e=3)
    pairs = list(itertools.product(heads,set(heads.values())))
    for trial in range(200):
        take = trial % (len(pairs)+1)
        rng.shuffle(pairs)
        kept = set(pairs[:take])
        terms = rng.choice(list(heads),size=trial%34).tolist()
        ids = [heads[t] for t in terms]
        seq = list(zip(terms,ids,strict=True))
        value = sample_key(rng.bytes(32))
        table = Table(terms,ids,kept,value)
        lookup = {e:np.array([value(e)]) for e in needed(seq,'first',kept)}
        expected = envelope(seq,'first',kept,lookup,1)
        got = table.certificate()
        assert table.n == next(iter(expected['clean']))
        for kind,name in (('sub','substitution'),('del','deletion'),('ins','insertion'),('clean','clean')):
            p = max(tail(n,int(s[0])) for n,s in expected[kind].items())
            if len(terms)<MIN_WORDS or (kind=='del' and len(terms)==MIN_WORDS):
                p = 1.
            assert p == getattr(got,name), (trial,kind)


def test_same_words_different_contexts():
    key = bytes(32)
    value = sample_key(key)
    terms = 'x a b y a b z a b'.split()
    ids = list(range(9))
    ids[2] = ids[5] = ids[8] = 15
    table = Table(terms,ids,{('a',15)},value)
    assert table.initial['a',15][:2] == (2,'x')
    assert table.n == 6
    # Delete or edit the first of several different contexts.
    _,_,overrides = table.recalculate((2,3,4),[])
    assert overrides['a',15][:2] == (5,'y')


def test_reader_against_actual_substitutions():
    path = os.environ.get('WM_TOKENIZER')
    if not path or not Path(path).exists():
        pytest.skip('set WM_TOKENIZER to the pinned Qwen3 .6B tokenizer')
    lex = Lexicon(vocabulary(path))
    key = bytes(32)
    for lang,text in [('ru','В саду у дома и в парке у дома было много деревьев'),
                      ('en','I keep a copy of the book and a copy of the letter')]:
        terms = words(text)
        assert Reader(lex,key,()).certify(text) == Ordinary(lex,key,mode='H').certify(text)
        common = load_common(lang)
        reader = Reader(lex,key,common)
        got = reader.certify(text)
        assert reader.detect(text) == got.clean
        deleted = [reader.detect(' '.join(terms[:i]+terms[i+1:])) for i in range(len(terms))]
        assert got.deletion == max(got.clean,*deleted)
        for i,word in itertools.product(range(len(terms)+1),set(terms)):
            assert got.insertion >= reader.detect(' '.join(terms[:i]+[word]+terms[i:]))
            if i<len(terms):
                assert got.substitution >= reader.detect(' '.join(terms[:i]+[word]+terms[i+1:]))
