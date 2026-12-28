"""Small, offline checks for the blinded GFusion evaluation."""
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from research.gfusion.scoring import aggregate, packet, ratings, read, verify_trace
from wassermark.wordcode import lexical_text


def test_trace_reveal_order_and_missing_prefix():
    tok = Tokenizer(models.WordLevel({'<unk>':0,'day':3,'and':4,'night':5},unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    ids = [3,4,5]
    events = [dict(position=i,token=t,ready=b,step=s) for i,t,b,s in
              [(1,4,False,1),(0,3,True,2),(2,5,False,2),(3,2,True,3)]]
    record = dict(ids=ids, text=tok.decode(ids), events=events, length=3,incomplete_utf8=False,
                  prompt_length=23, prefill=0, eos=True, computed=4, calls=3,
                  ready=2, ready_before=1, off_prefix=1, simultaneous=2, units=3, aligned=0,raced=0)
    verify_trace(record,tok)
    events[2]['ready'] = True
    with pytest.raises(ValueError):
        verify_trace(record,tok)
    events[2]['ready'] = False
    events[2]['token'] = 7
    with pytest.raises(ValueError):
        verify_trace(record,tok)


def test_packet_roundtrip_and_rejection(tmp_path):
    labels = {'plain':'1010','local':'1101','local8':'1111'}
    records = {(i,a):{'text':v} for i in range(6) for a,v in labels.items()}
    packet_rows = packet(records, [dict(id=i) for i in range(6)])
    path = tmp_path/'grades'
    path.write_text('\n'.join(' '.join(r['candidates']) for r in packet_rows))
    assert ratings(path)=={k:v['text'] for k,v in records.items()}
    path.write_text('1111 1000 2\n')
    with pytest.raises(ValueError):
        ratings(path)


def test_russian_retyping_and_six_edits():
    sample = 'Влага поступает в воздух и образует мельчайшие капли воды.'
    letters = [chr(i) for i in range(ord('а'),ord('я')+1)]
    tok = Tokenizer(models.BPE({s:i+3 for i,s in enumerate(letters)},[]))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trial = read(dict(key=3211, text=sample,payload=37),tok)
    assert len(trial['metrics'])==22
    assert trial['metrics']['clean']==trial['metrics']['typed']
    assert aggregate([trial], 'local8', 'forced')['n']==5
    assert aggregate([trial], 'local', 'clean')['n']==1


def test_wrong_release_and_retention():
    def event(value,p):
        return dict(payload=value,data_p=p,tie=False)
    m = dict(clean=event(143,.0001), **{f'forced_{j}':a for j,a in enumerate([
        event(143,.0002),event(245,.009),event(143,.002),event(143,.2),event(245,.9)])})
    s = aggregate([dict(metrics=m,target=143)], 'local8','forced')
    assert s['0.01']==dict(accepted=3,refused=2,started=5,retained=2,exact=2,wrong=1)
    assert s['0.001']==dict(accepted=1,refused=4,started=5,retained=1,exact=1,wrong=0)
