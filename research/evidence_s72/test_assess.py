import pytest
from .assess import analyze, decode, edit, packets, verify_row
from .channel import Evidence
from .pilot import bank_data, summarize
from .text import load
from .write import assignments


def test_pilot_report():
    assert len(bank_data())==3
    for name in ("lexical","cosine"):
        assert load("summary")[name]==summarize(load(name))


def test_edit_stays_textual():
    assert edit("alpha\nbeta gamma.")=="alpha\ndetail gamma."
    assert edit("")==""


def test_blind_packets_and_mark_zero():
    rows={f"ar06-{i+1}":dict(j,text="A test.",model="ar06",capped=False,tokens=3,seconds=1.)
          for i,j in enumerate(assignments())}
    pack=packets(rows,1)
    assert list(pack)!=list(packets(rows,2))
    assert all(set(r)=={"id","core","details","question","text"} and len(r["details"])==6 for r in pack.values())
    q={str(who):{k:dict(grade="1111") for k in rows} for who in (1,2)}
    s={"cosine":{"rows":{}}}
    def set_row(k,blank=False):
        r=rows[k]
        f=Evidence.build([3*int(x in r["plan"]) for x in range(40)])
        values=decode(r,None if blank else f)
        obs=dict(values=values,top=[] if blank else sorted(f.top),scores=None if blank else list(f.scores))
        s["cosine"]["rows"][k]={a:obs for a in ("clean","edit","ru")}
    for k in rows:
        set_row(k)
    def grade():
        return analyze(rows,q,s)["ar06"]
    assert grade()["passed"]
    assert grade()["read"]["cosine"]["100/hard/clean"]["ok"]==6
    set_row("ar06-1",True)
    set_row("ar06-2",True)
    assert grade()["passed"]
    assert grade()["read"]["cosine"]["100/hard/clean"]["refused"]==2
    for k in ("ar06-3","ar06-4"):
        q["1"][k]["grade"]="1011"
    assert not grade()["passed"]
    s["cosine"]["rows"]["ar06-1"]["ru"]["values"]["100"]["hard"]=0
    with pytest.raises(ValueError,match="incorrect decoding"):
        grade()


def test_assignment_audit():
    class Tokenizer:
        def encode(self,x,**kw):
            return type("Batch",(),{"ids":[0]})()
        def decode(self,ids,**kw):
            return 'test'
    job=next(assignments())
    row=dict(job,model="ar06",ids=[0],tokens=1,partial=False,text="test",capped=False,
             prompt_tokens=1,seconds=1,sampling=.01,decisions=2,forwards=2,masked=0)
    verify_row("ar06",Tokenizer(),job,row)
    for k,v in (("id",2),("seed",0),("index",2),("plan",[]),("tokens",2),("text","other"),("partial",True)):
        with pytest.raises(ValueError):
            verify_row("ar06",Tokenizer(),job,dict(row,**{k:v}))


def test_all_published_writers():
    from .assess import HERE,collect
    rows=collect(HERE/"writer")
    assert len(rows)==12 and len(load("writer_ru")["ru"])==12
    summary=analyze(rows,load("writer_quality"),load("writer_scores"))
    assert summary==load("writer_summary")
    assert all(not result["passed"] for result in summary.values())
    for key,n in (("fast",1),("ar06",3)):
        result=summary[key]
        assert result["factual"]==0
        assert result["read"]["cosine"]["100/hard/clean"]["ok"]==0
        assert result["read"]["cosine"]["100/reserve/clean"]["ok"]==n
        assert all(cell["wrong"]==0 for algorithm in result["read"].values() for cell in algorithm.values())
