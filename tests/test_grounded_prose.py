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
