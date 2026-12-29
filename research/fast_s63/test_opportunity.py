from collections import Counter

import pytest

from research.fast_s63.opportunity import combined
from research.fast_s63.archive import jobs


def test_conditional_markers_have_distinct_denominators():
    dataset={}
    for arm in 'ABC':
        rows=[]
        for i,j in enumerate(jobs()[:4]):
            score={'H':{'0.01':{'clean':128,'worst':64}}}
            counts={"full":score}
            if i!=0:
                counts["80"]=score
            rows.append(dict(id=j["id"],marker={} if arm=='C' else counts))
        dataset[arm]=dict(rows=rows,totals=Counter(answers=4))
    report=combined(dataset)
    assert report['A']['eligible']['80']==3
    assert report['A']['eligible']['full']==4
    assert report['A']['probabilities']['80/H/0.01/clean']==.5
    assert report['A']['probabilities']['full/H/0.01/worst']==.25
    assert report['C']['probabilities']=={}


def test_gate_requires_both_reviews_and_coverage():
    scores={}
    reviews={i:{'rows':{}} for i in [1,2]}
    for arm in 'ABC':
        totals=Counter(answers=4,words=100,ready_heads=60,event_entropy_bits=50)
        rows=[dict(id=j['id'],marker={}) for j in jobs()[:4]]
        for k,r in enumerate(rows):
            name=arm+'-'+r['id']
            reviews[1]['rows'][name]=dict(marks='11111')
            reviews[2]['rows'][name]=dict(marks='11111' if k<2 and arm=='B' else '11011')
        scores[arm]=dict(totals=totals,rows=rows)
    scores['A']['totals']['event_entropy_bits']=100
    report=combined(scores,reviews)
    assert report['B_pass'] and report['B']['agreement']==18
    assert report['B']['accepted']==dict(C=4,F=4,L=2,E=4,R=4,all=2,CF=4,LER=2)
    assert report['A']['accepted']['all']==0
    scores['B']['totals']['ready_heads']=59
    assert not combined(scores,reviews)['B_pass']
    scores['B']['totals']['ready_heads']=60
    scores['A']['totals']['event_entropy_bits']=101
    assert not combined(scores,reviews)['B_pass']
    scores['A']['rows'].pop()
    with pytest.raises(ValueError):
        combined(scores,reviews)
