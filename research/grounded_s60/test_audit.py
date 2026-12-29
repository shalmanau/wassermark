"""Audit synthetic records with the same document pairing as the S60 run."""
from pathlib import Path
import json
import pytest
from research.grounded_s60.items import HERE
from research.grounded_s60.audit import source,copy_fraction,masked,verify_row,analyze
from research.trace_s49.audit import BASE,digest


def fixture(tmp_path,profile):
    cfg=json.loads((HERE/(profile+"_gate.json")).read_bytes())
    manifest={f:digest((BASE/f).read_bytes()) for f in [cfg["entry"],*cfg["files"]]}
    manifest["gate.jsonl"]=digest((HERE/"gate.jsonl").read_bytes())
    (tmp_path/"source_manifest.json").write_text(json.dumps(manifest))
    return source(tmp_path,profile,"gate")


def test_pairing(tmp_path):
    for profile in ('ar4','paired'):
        subset,sha,items=fixture(tmp_path,profile)
        assert len(subset)==2 and len(sha)==64
        blind=list(masked((i,j,{}) for i,j in enumerate(items)))
        for k in range(0,len(items),4):
            assert len({j['prompt'] for tag,j,row in blind[k:k+4]})==1
            assert len({j['prompt'] for j in items[k:k+4]})==2
        path=tmp_path/"source_manifest.json"
        data=json.loads(path.read_text())
        data['unexpected.bin']='not accepted'
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            source(tmp_path,profile,'gate')


def test_overlap():
    assert copy_fraction("A Bc do е ё.","a bc do Е е") == 1
    assert copy_fraction("a a b c d X","a b c d") == pytest.approx(1/3)
    assert copy_fraction("a b c","a b c") is None


def test_incomplete(tmp_path):
    class Tok:
        def encode(self,x,**kw):
            return type("Batch",(),{"ids":[0]})()
        def decode(self,ids,**kw):
            return 'test'
    job=fixture(tmp_path,"ar4")[2][0]
    row=dict(job,model="ar4",prompt_tokens=1,ids=[5],tokens=1,partial=False,text="test",
             capped=False,decisions=2,masked=0,forwards=2,sampler_s=.2,race_s=.1)
    verify_row(Tok(),job,row,"ar4",35)
    for k,v in (('partial',True),('tokens',2),('ids',[-3]),('forwards',1),('seed',0),('text','test.')):
        with pytest.raises(ValueError):
            verify_row(Tok(),job,dict(row,**{k:v}),"ar4",35)


def test_decision(tmp_path):
    items=fixture(tmp_path,"paired")[2]
    fake=[]
    q={str(i):{'rows':{}} for i in (1,2)}
    s={}
    for i,job in enumerate(items[:16]):
        tag=str(i)
        rec=dict(job,model='fast',text="x y z a b",tokens=5,forwards=5,decisions=5,masked=0,
                 capped=False,partial=False,seconds=1.,sampler_s=.1,race_s=.05)
        fake.append((tag,job,rec))
        hit=job["id"]<=2 and job["mode"]=="notes"
        val={'clean':.003 if hit else .04,'worst':.009 if hit else .09}
        s[tag]=dict(nwords=5,measures={'pivot':dict(values=val,calibrated=val)})
        for r in q.values():
            r["rows"][tag]=dict(marks="11111")
    assert analyze(fake,s,q)['groups']['fast-en']['expand']
    for tag,job,_ in fake:
        if job['id']==2 and job['arm']=='pivot':
            q['1']['rows'][tag]['marks']='01111'
    assert not analyze(fake,s,q)['groups']['fast-en']['expand']


def test_published():
    from research.grounded_s60.publish import render,gate
    assert (HERE/"TABLES.md").read_text()==render()
    assert not any(v["expand"] for profile in ("ar4","paired") for v in gate(profile).values())
