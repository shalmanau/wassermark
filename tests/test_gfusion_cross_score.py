"""No model or texts are needed to verify D4d reconstruction and decision logic."""
from collections import Counter
import json
from types import SimpleNamespace

import pytest

pytest.importorskip('torch')
pytest.importorskip('transformers',minversion='4.57.6')

from research.gfusion import cross, cross_score as audit
from wassermark.prose_payload import ProsePayload
from wassermark.walsh_clock import Decoding


class Letters:
    def encode(self,text,**kwargs):
        return SimpleNamespace(ids=[ord(t) for t in text])

    def decode(self,ids,**kwargs):
        return ''.join(chr(t) for t in ids)


def test_trace_uses_canonical_for_units_only():
    tok = Letters()
    qwen = SimpleNamespace(encode=lambda t,**kwargs: SimpleNamespace(ids=[131,57]))
    k,seed,b,v = cross.parameters(0,'plain')
    row = dict(index=0,arm='plain',profile='cool',prompt_length=1088,prefill=34,
               key=k,seed=seed,bits=b,payload=v,rival_mass=.1,competitive=1,
               computed=3,cooled=2,raced=0,aligned=0,off_prefix=0,units=2,
               ids=[65,66],text='AB',length=2,incomplete_utf8=False,eos=True,
               events=[dict(step=1,token=t,position=i,ready=i==0)
                       for i,t in enumerate((65,66,2))],
               ready=2,ready_before=1,simultaneous=2,calls=1)
    def check():
        stamp = {x:y for x,y in row.items() if x not in ('ids','text','events')}
        audit.check_row(row,stamp,(0,'plain','cool'),tok,qwen)
    check()
    row['cooled'] = 1
    with pytest.raises(ValueError,match='competition'):
        check()
    row['cooled'] = 2
    row['units'] = 1
    with pytest.raises(ValueError,match='address'):
        check()


def test_balanced_blind_assignment(tmp_path):
    keys = [k for group in audit.order() for k in group]
    assert set(keys)=={(i,p,a) for i,a,p in cross.jobs()} and len(keys)==48
    rows = {k:dict(text='Зимой снег белый '+str(j)) for j,k in enumerate(keys)}
    questions = [dict(id=i,criterion='brief',prompt='Почему?') for i in range(6)]
    assert audit.packet(rows,questions,tmp_path)==audit.packet(rows,questions,tmp_path,check_only=True)
    for code in audit.GROUPS:
        path = tmp_path/f'ratings-{code}.json'
        path.write_text(json.dumps([[dict(grade='1011',old='зимой',new='зимою')]*8]*2))
    results,proof = audit.grades(tmp_path,rows)
    assert set(proof)==set(audit.GROUPS)
    assert len(results)==48
    assert all(v==('1011','зимою снег белый') for v in results.values())
    assert audit.change('здесь',None,None) is None
    with pytest.raises(ValueError):
        audit.change('много снега много','много','множество')
    with pytest.raises(ValueError):
        audit.change('здесь','здесь','в этом месте')
    rows[keys[0]]['text'] = 'изменен'
    with pytest.raises(ValueError):
        audit.packet(rows,questions,tmp_path,check_only=True)


def test_joint_classification_and_gate():
    s = {b:Decoding(71,1.,1,1,1) for b in (0,8,16)}
    row = dict(arm='8',bits=8,payload=88)
    assert audit.outcome(s,row,.01)=='refusal'
    s[8] = Decoding(71,.001,1,1,1)
    assert audit.outcome(s,row,.01)=='wrong_number'
    assert audit.outcome(s,dict(row,payload=71),.01)=='correct'
    assert audit.outcome(s,dict(row,arm='plain'),.01)=='false'
    assert audit.outcome(s,dict(row,bits=16),.01)=='wrong_width'
    groups = {e:Counter(started=20,retained=16) for e in audit.EDITS}
    groups['clean'] = Counter(strict_correct=4)
    assert audit.gate(groups)
    groups['forced']['wrong_width'] = 1
    assert not audit.gate(groups)
    groups['forced'] = Counter(started=20,retained=15)
    assert not audit.gate(groups)


def test_all_22_edits_and_editor():
    text = 'Ранней весной снег постепенно тает и появляется первая трава.'
    reader = ProsePayload(Letters(),cross.native.secret(3643))
    row = dict(text=text,arm='8',bits=8,payload=175,units=len(reader.local.ids(text)))
    edit = audit.change(text,'постепенно','медленно')
    result = audit.trial(row,'1111',edit,reader)
    assert result['editor_bpe']
    for d in result['levels'].values():
        assert d['clean']==d['typed']
        assert d['editor']['n']==1 and sum(c['n'] for c in d.values())==23
    assert result['guessed']['forced']['bits']==40


def test_r4_independent_recheck():
    from research.gfusion import cross_extra as extra
    from research.ordinary_prose import evaluate as r4
    from wassermark.combined import CombinedReader,CombinedKey
    text = 'Сравниваем два чтения одного небольшого абзаца в обычной прозе.'
    tok = Letters()
    reader = CombinedReader(tok,CombinedKey.demo(3643))
    row = dict(index=0,arm='8',bits=8,payload=175,key=3643,text=text,seconds=1.,
               units=len(reader.prose.local.ids(text)))
    edit = audit.change(text,'небольшого','малого')
    result = audit.trial(row,'1111',edit,reader.prose)
    data = extra.normalized(row,('1111',edit))
    stats = r4.aggregate([data],[r4.results(data,reader)])
    result['quality'] = {'strict':1}
    assert extra.concordance(result,stats)==46
    assert stats['tests']['R5/0.01']['every']['n']==len(text.split())
    result['levels']['0.01']['clean']['wrong_number'] += 1
    with pytest.raises(ValueError):
        extra.concordance(result,stats)
