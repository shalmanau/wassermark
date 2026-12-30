import random
import pytest
pytest.importorskip('bchlib')
from research.meaning_bag.code import BITS,Bag
from wassermark.meaning_text import Edit,words


@pytest.mark.parametrize('t',[2,4,6])
def test_stated_word_edit_budget(t):
    codec=Bag(t)
    rng=random.Random(18)
    for _ in range(120):
        x=rng.getrandbits(BITS)
        data=x.to_bytes(BITS//8,'little')[:codec.k]
        full=int.from_bytes(data+codec.bch.encode(data),'little')
        assert codec.project(full)&((1<<codec.check)-1)==0
        ix=rng.sample(range(BITS),t)
        noisy=full^sum(1<<j for j in ix)
        d=bytearray(noisy.to_bytes(BITS//8,'little'))
        msg,ecc=d[:codec.k],d[codec.k:]
        assert codec.bch.decode(msg,recv_ecc=ecc)==t
        codec.bch.correct(msg,ecc)
        assert data==msg
        assert codec.project(x^noisy)==codec.project(x)^codec.project(noisy)


@pytest.mark.parametrize('t',[2,4,6])
def test_blind_string_packet(t):
    codec=Bag(t)
    text=' '.join('old'+str(i) for i in range(185))
    pos=0
    edits=[]
    for i,w in enumerate(words(text)):
        edits.append(Edit(pos,pos+len(w),'new'+str(i)))
        pos+=len(w)+1
    _,out=codec.write(text,edits,'да')
    assert out and codec.read(out.text)==('да',0)
    seq=list(words(out.text))
    for j in range(10):
        modified=seq.copy()
        for i in range(t//2):modified[j+30*i]='другой'+str(i)
        assert codec.read('! '.join(reversed(modified))).message=='да'
        assert codec.read(' '.join(seq[t:])).message=='да'


def test_resolve_definite_and_uncertain_readings():
    from wassermark.meaning_bag import reconcile
    from wassermark.meaning_protocol import Conflict
    from wassermark.meaning_sparse import Found
    weak=Found('x','C')
    y=Found('y','E3')
    assert reconcile(weak,[y])==y
    assert reconcile(weak,[])==weak
    assert reconcile(Found('y','A',True),[y])==y
    assert reconcile(None,[y,y])==y
    assert isinstance(reconcile(Found('x','B'),[y]),Conflict)
    assert isinstance(reconcile(None,[y,Found('z','E2')]),Conflict)


@pytest.mark.parametrize('budget',[1,2,3])
def test_provider_to_endpoint_after_edit(budget):
    from wassermark.meaning_provider import Proposals,read
    from wassermark.meaning_app import app_for
    from fastapi.testclient import TestClient
    import string
    orig=['first'+string.ascii_lowercase[j%26]+string.ascii_lowercase[j//26] for j in range(174)]
    source=' '.join(orig)
    changes=[]
    for j,w in enumerate(orig):
        pos=source.index(w)
        changes.append(Edit(pos,pos+len(w),'next'+w[5:]))
    q=Proposals(source,len(changes),tuple(changes)).write('да',protect_words=budget)
    assert q.protected
    parts=q.text.upper().split()
    parts[:budget]=['changed']*budget
    text='? '.join(parts)
    assert read(text).message=='да'
    with TestClient(app_for(None)) as client:
        reply=client.post('/api/reveal',json={'text':text},headers={'X-Wassermark':'1'})
    assert reply.json()['message']=='да'
