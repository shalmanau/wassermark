import json
import pytest
torch=pytest.importorskip('torch')
pytest.importorskip('transformers')
from research.grounded_prose import generate as gen
from research.grounded_prose.blind import permutations, ratings


def test_precommit(tmp_path,monkeypatch):
    queries=tmp_path/'questions'
    queries.write_text(''.join(json.dumps(dict(source=str(i),prompt='Question?',answer='Yes',support='Evidence.'))+'\n'
                               for i in range(6)))
    with pytest.raises(ValueError):
        gen.requests(queries)
    monkeypatch.setattr(gen,'DATA',gen.digest(queries))
    jobs=gen.requests(queries)
    assert len(jobs)==30 and all(j['seed']==67200+i//5 for i,j in enumerate(jobs))
    for i in range(6):
        group=jobs[5*i:5*i+5]
        assert len({q['prompt'] for q in group})==1
        assert {j['arm'] for j in group}==set(gen.ARMS)
        assert all(j['payload'] is None if j['bits']==0 else 0<=j['payload']<1<<j['bits'] for j in group)
    keyseq=sum(list(permutations()),[])
    assert len(keyseq)==len(set(keyseq))==60
    assert {m for m,_,_ in keyseq}=={'ar','fast'}
    path=tmp_path/'grades'
    path.write_text(('111 '*10+'\n')*5)
    with pytest.raises(ValueError):
        ratings(path)
    path.write_text(('111 '*10+'\n')*6)
    assert list(ratings(path))==keyseq


def test_temperature():
    class Reader:
        def forward_done(self,device): pass
        def draw(self,v,i,prefix):
            torch.testing.assert_close(v/gen.r2s.base.TEMP,torch.tensor([0.,1.,-1.]))
            return i
    assert gen.Temperature(Reader(),.75).draw(torch.tensor([0.,.75,-.75]),7,[])==7
    with pytest.raises(ValueError):
        gen.Temperature(Reader(),0.)


def test_s13_prompts():
    from pathlib import Path
    from research.grounded_prose.examples import requests
    tasks=requests(Path('research/semantic_examples/pilot.jsonl'))
    assert len(tasks)==12
    assert {t['channel'] for t in tasks}=={'plain'}
    assert {t['bits'] for t in tasks}=={0}
    assert [t['seed'] for t in tasks[::2]]==[t['seed'] for t in tasks[1::2]]
    assert {t['arm'] for t in tasks}=={'plain','marked'}


def test_joint_quality_gate():
    from collections import Counter
    from research.grounded_prose.evaluate import classify,gate
    from wassermark.walsh_clock import Decoding
    x={b:Decoding(0,.01,1,10,10) for b in (0,8,16)}
    assert classify(x,8,0,.01,False)=='silent'
    x[8]=Decoding(0,.001,1,10,10)
    assert classify(x,8,0,.01,False)=='right'
    assert classify(x,16,0,.01,False)=='wrong'
    assert classify(x,0,None,.01,True)=='false'
    assert gate(4,5,Counter(strict_right=3),Counter(strict_right=12))
    assert not gate(4,6,Counter(strict_right=4),Counter(strict_right=17))
    assert not gate(5,5,Counter(strict_right=4),Counter(strict_right=17,wrong=1))
