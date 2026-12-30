"""Secondary profiles provide partial robustness while keeping old frames readable."""
import re
import pytest
from wassermark.meaning_sparse import ANCHORS,Projection,write_sparse,read_all
from wassermark.meaning_protocol import read
from wassermark.meaning_text import apply,Edit,SEED,_pieces,encode
from wassermark.meaning_short import write_short


S=' '.join(f'В городе {j} он провёл встречу с участниками.' for j in range(35))
EDS=[Edit(*m.span(),'потом он') for m in re.finditer(r'\bон\b',S)]


def test_projections_are_local_including_insertions():
    assert 'он' in ANCHORS and 'участниками' not in ANCHORS
    pr=Projection(_pieces(S),SEED)
    val=pr.value()
    for ed in EDS[::3]:
        val^=pr.delta(ed)[2]
    written=apply(S,EDS[::3])
    assert Projection(_pieces(written),SEED).value()==val
    assert Projection(_pieces(written.replace('встречу','беседу')),SEED).value()==val
    assert Projection(_pieces(written.replace('он','она',1)),SEED).value()!=val


def test_strong_and_short_sparse_reads_never_need_original():
    for compact in (False,True):
        q=write_sparse(S,'ж',EDS,short=compact)
        assert q and q.edits and not q.protected
        result=read(' '.join(q.text.upper().split()))
        assert result.message=='ж' and not result.corrected
        assert result.tentative==q.tentative and result.method in ('D','D-short')
        assert read(q.text.replace('встречу','беседу'))==result
        assert read_all(q.text)==result
    assert write_sparse(S,'два',EDS,short=True) is None
    assert not write_sparse('Ветер усилился.','1',[])


def test_legacy_and_compact_reads_do_not_require_a_size():
    for q in (encode(S,'x',EDS),write_short(S,'я',EDS)):
        assert q and read(q.text).message in ('x','я')
    assert read('') is None
    assert read('         ') is None


def test_public_reader_distinguishes_uncertainty():
    pytest.importorskip('fastapi')
    pytest.importorskip('httpx')
    from fastapi.testclient import TestClient
    from wassermark.meaning_app import app_for
    class Writer:
        def hide(self,text,message,*,short=False):
            return write_sparse(text,message,EDS,short=short)
    c=TestClient(app_for(Writer()),headers={'X-Wassermark':'1'})
    for short in (True,False):
        out=c.post('/api/hide',json=dict(text=S,message='ж',short=short)).json()
        assert out['ok']
        value=out['text'].replace('встречу','беседу')
        readback=c.post('/api/reveal',json=dict(text=value)).json()
        if out['short']:
            assert not readback['ok'] and readback['possible']=='ж'
        else:
            assert readback['ok'] and readback['message']=='ж'
