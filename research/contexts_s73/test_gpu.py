from collections import Counter
import json
import time

import pytest

torch=pytest.importorskip("torch")
pytest.importorskip("transformers")
from research.contexts_s73 import items,gpu,bundle
from research.grounded_s60.test_gpu import Net,threads
from research.live_trial_s55.generate import Trial
from research.refine_s68.adapter import Writer


def test_bundle():
    for profile in ("ar4","paired"):
        conf=bundle.configuration(profile)
        assert json.loads((items.HERE/(profile+".json")).read_bytes())==conf
        rows=gpu.check(items.HERE/"questions.jsonl",conf["args"][3])
        assert len(rows)==108 and len({(r["source"],r["arm"]) for r in rows})==108
        for arm in items.ARMS:
            selected=[r for r in rows if r["arm"]==arm]
            assert len({r["prompt"] for r in selected})==18
            assert set(Counter(r["key"] for r in selected).values())=={3}
        for i in range(0,len(rows),6):
            assert len({(r['source'],r['id'],r['key'],r['lang']) for r in rows[i:i+6]})==1
            assert len({r["prompt"] for r in rows[i:i+6]})==1
            assert len({r["seed"] for r in rows[i:i+6]})==1
    with pytest.raises(ValueError):
        gpu.check(items.HERE/"questions.jsonl","wrong")


def test_ar_batch():
    net=Net("ar4")
    sample=list(items.jobs())[54:60]
    with gpu.sampler():
        trials=[gpu.base.Trial(net.tokenizer,r) for r in sample]
        for j,t in zip(sample,trials,strict=True):
            assert isinstance(getattr(t,"writer",None),Writer)==(j["arm"]=="split")
            if j["arm"]=="split":
                assert t.arm=="pivot" and t.writer.common==gpu.load_common("ru")
        seqs=gpu.base.batch(net,[[0]]*6,trials,net.device,5)
        assert list(map(len,seqs))==[1,5,5,5,5,5]
    assert gpu.base.Trial is Trial


@pytest.mark.parametrize("name",["ar","fast"])
def test_pair(tmp_path,monkeypatch,name):
    driver=gpu.base.driver
    net=Net(name)
    monkeypatch.setattr(driver,"load",lambda *a:(net,net,{}))
    monkeypatch.setattr(driver,"cache_check",lambda *a:None)
    monkeypatch.setattr(driver,"statistics",lambda *a:[])
    sample=list(items.jobs())[:6]
    with gpu.sampler():
        driver.one_model(name,sample,tmp_path,tmp_path,[],dict(models={},limit=14,temp=.75),time.perf_counter())
    ans=[json.loads(s) for s in (tmp_path/(name+".jsonl")).read_text().splitlines()]
    assert len(ans)==6
    for row,job in zip(ans,sample,strict=True):
        assert all(row[k]==v for k,v in job.items() if k not in ("system","prompt","channel"))
        assert row["model"]==name and row["decisions"]==14 and row["tokens"]==14
        assert net.tokenizer.decode(row["ids"],skip_special_tokens=False)==row["text"]
