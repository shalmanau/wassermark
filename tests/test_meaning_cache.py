from concurrent.futures import ThreadPoolExecutor
import pytest
from wassermark.meaning_syntax import _Parser,parse_session


def test_repeated_parsing_stays_within_one_invocation_even_on_failure(monkeypatch):
    counts=[]
    def invoke(self,words):
        counts.append(words)
        return ()
    monkeypatch.setattr(_Parser,'_parse',invoke)
    parser=object.__new__(_Parser)
    other=object.__new__(_Parser)
    tokens=('Слова', 'помнят', 'контекст')
    with pytest.raises(RuntimeError):
        with parse_session() as local:
            parser.parse(tokens)
            parser.parse(tokens)
            assert len(counts)==1
            other.parse(tokens)
            assert len(counts)==2
            with parse_session() as inner:
                parser.parse(tokens)
            assert not inner and len(counts)==3
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(parser.parse,tokens).result()
            assert len(counts)==4
            parser.parse(tokens)
            assert len(counts)==4
            raise RuntimeError
    assert not local
    parser.parse(tokens)
    assert len(counts)==5
