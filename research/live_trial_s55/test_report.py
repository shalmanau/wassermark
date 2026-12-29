"""Audit denominators, paired contrasts and the aggregate of the blind judgements."""
import pytest
from research.live_trial_s55.report import HERE, criterion, count, difference, read, report


def test_repeated_passes_over_marks():
    assert count(iter(["11011","10110","11111"]))==dict(C=3,F=2,L=2,E=3,R=2,CF=2,LER=1,CFLER=1)
    assert criterion("11110","CF") and not criterion("10111","CF")


def test_paired():
    assert difference({1:True,2:False},{1:False,2:False})==dict(n=2,left_only=1,right_only=0,delta=.5,p=1.)
    assert difference({k:True for k in range(8)},{k:False for k in range(8)})['p']==2/256
    with pytest.raises(ValueError):
        difference({1:True},{2:True})


@pytest.mark.parametrize('arch',('ar4','fast'))
def test_all_questions_and_scores(arch):
    result=report(arch,["gate"])
    assert result==read(HERE/f"report_{arch}_gate.json")
    samples=read(HERE/f"quality_{arch}_gate.json")
    for arm,data in result["arms"].items():
        ids=[f"{i:02d}-{arm}" for i in range(1,5)]
        assert data["n"]==4
        for bit,letter in enumerate("CFLER"):
            expected=sum(all(samples[j]["rows"][k]["marks"][bit]=="1" for j in ('1','2')) for k in ids)
            assert expected==data["quality"]["both"][letter]
        v=data['measures']['pivot']
        for view in ('calibrated','values'):
            for t in v[view].values():
                assert t['clean']==t['retype']
                for event in t.values():
                    assert t['worst']['pass']<=event['pass']<=4
                    assert event['CFLER']<=event['CF']<=event['pass']
                    assert event['stable_CFLER']<=event['stable_CF']<=event['original_and_edit']
                    assert event['original_and_edit']<=min(t['clean']['pass'],event['pass'])
                assert t['clean']['CFLER']<=data['quality']['both']['CFLER']


def test_paired_contrasts_always_require_detection_before_edit():
    result=report('ar4',["gate","complete","compare"])
    assert result==read(HERE/"report_ar4_compare.json")
    for pair,values in result["contrasts"].items():
        left,right=pair.split("-")
        for key,row in values.items():
            if "." not in key:
                continue
            alpha,edit,requirement=key.rsplit(".",2)
            stat="stable_CFLER" if requirement=="CFLER" else "original_and_edit"
            l,r=(result["arms"][arm]["measures"][arm]["values"][alpha][edit][stat] for arm in [left,right])
            assert l-r==row["left_only"]-row["right_only"]
