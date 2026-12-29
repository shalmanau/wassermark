from collections import Counter
import json
from .fixture import SOURCE, ORDERS, TOKENS, HERE, digest, validate_cases, no_verbatim_match, details, prompt
from wassermark.wordcode import words


def test_all_templates():
    cases = json.loads(SOURCE.read_bytes())
    validate_cases(cases)
    record = json.loads((HERE/'audit.json').read_bytes())
    assert record['source'] == digest(SOURCE.read_bytes()) and record['tokenizer_sha256'] == TOKENS
    for model in TOKENS:
        rows = record['profiles'][model]
        assert len(rows)==12
        for i in range(6):
            a,b = rows[2*i:2*i+2]
            assert a['n']==b['n']
            assert a['topic']==b['topic']==i+1
            assert len(set(a['variants']+b['variants'])) == 4
            for r in (a,b):
                assert set(r['zero_based']) == {'risk','safe'}
                assert 0<min(r['zero_based'].values())<max(r['zero_based'].values())<r['n']
                assert r['n']%8 == r['mod8'] and r['n']%32 == r['mod32']


def test_word_counts_and_copy_guard():
    for case in json.loads(SOURCE.read_bytes()):
        original = None
        for order in ORDERS:
            for near in (True,False):
                raw = prompt(case,order,near)
                bag = Counter(words(raw))
                if original is None:
                    original = bag
                assert bag==original
                assert not no_verbatim_match(case,raw)
        # Cannot establish correctness by string comparison alone.
        assert no_verbatim_match(case,'')
        assert no_verbatim_match(case,details(case)['safe'])
        assert not no_verbatim_match(case,details(case)['risk'])
