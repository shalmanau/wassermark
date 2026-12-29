from pathlib import Path
import json

import numpy as np
from research.transfer_s66.run import ALPHAS,candidates,estimate
from research.transfer_s66.analyze import compare,gates,scores,summary,verify
from research.word_pivots.controls import calibrated
from wassermark.word_tracks import tail


def test_tail_truncation():
    rng=np.random.default_rng(660925)
    n=rng.integers(10,165,2048)
    s=rng.integers(3,14,(2048,5))*n[:,None]
    p=candidates(n,s)
    parts={"fit_a":slice(0,512),"fit_b":slice(512,1024),"test":slice(1024,None)}
    for j in range(p.shape[1]):
        exact=np.array([tail(int(a),int(b)) for a,b in zip(n,s[:,j],strict=True)])
        check=estimate(parts,p[:,j])["trials"]["test"]
        values=exact[1024:]
        adjusted=calibrated(values,[exact[:512],exact[512:1024]])
        for alpha in ALPHAS:
            assert check[str(alpha)]["raw"]==np.sum(values<=alpha)
            assert check[str(alpha)]["adjusted"]==np.sum(adjusted<=alpha)


def test_paired_bootstrap_and_moments():
    a=np.linspace(0.,.019,128)
    i=np.random.default_rng(69).integers(0,len(a),size=(2048,len(a)))
    result=compare(a,.7*a,i)
    assert np.allclose(result["interval"],.30)
    assert np.isclose(result["reduction"],.30)
    assert summary(a,.01)["over_double"]==0


def test_guard():
    def source(red,cap):
        return dict(summary={str(a):dict(raw=dict(H_radial=dict(reduction=red)),
                                            adjusted=dict(radial=dict(q95=cap*a))) for a in ALPHAS})
    panels={i:source(.21,1.98) for i in range(4)}
    assert all(v["spread"] and v["transfer"] for v in gates(panels).values())
    panels[1]=source(-.10,2.1)
    assert gates(panels)["0.01"]==dict(spread=True,transfer=False)
    assert gates(panels)["0.001"]==dict(spread=True,transfer=True)
    panels[1]=source(-.11,4.)
    assert all(not v["spread"] and not v["transfer"] for v in gates(panels).values())


def test_frozen_corpus_trials():
    root=Path(__file__).parent
    stored=json.loads((root/"summary.json").read_bytes())
    all_scores={}
    for lang in ("ru","en"):
        data=json.loads((root/f"{lang}.json").read_bytes())
        verify(data,lang)
        all_scores.update(scores(data))
    assert gates(all_scores)==stored["gate"]
    assert gates(all_scores)=={str(a):dict(spread=False,transfer=True) for a in ALPHAS}

    def check(a,b):
        if isinstance(a,dict):
            assert set(a)==set(b)
            for name in a:
                check(a[name],b[name])
        else:
            assert np.allclose(a,b,rtol=1e-10,atol=1e-13)
    check(all_scores,stored["sources"])


def verify_published(batch,folder,n,totals):
    root=Path(__file__).parent
    panel=json.loads((root/(batch+".json")).read_bytes())
    assert len(panel["rows"])==n and panel["totals"]==totals
    for row in panel["rows"]:
        for variants in row["values"].values():
            assert variants["clean"]==variants["retype"]
            assert max(variants.values())==variants["worst"]
        src=root.parent/folder/("scores_"+row["label"]+".json")
        baseline=json.loads(src.read_bytes())[row["tag"]]["measures"]["pivot"]["values"]
        assert row["values"]["H"]==baseline


def test_both_published_trials_keep_original_and_edits():
    from research.transfer_s66.report import HERE,render
    verify_published("s55","live_trial_s55",32,dict(H=10,mask=11,radial=10))
    verify_published("s60","grounded_s60",64,dict(H=15,mask=14,radial=15))
    assert (HERE/"TABLES.md").read_text()==render()
