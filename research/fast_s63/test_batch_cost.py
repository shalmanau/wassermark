"""Numerical schedule checks for the actual archived traces and artificial edge cases."""
from itertools import product
from .batch_cost import bounds, stage, together, archive


def test_stages_and_finalization():
    assert [stage(0,i) for i in range(9)] == [0]+[1]*7+[2]
    assert [stage(31,i) for i in range(3)] == [4,5,6]
    for offset in range(32):
        for n in (1,2,7,9,16,30,31,32,33,63,64):
            possible = {0} | {stage(offset,j) for j in range(n)}
            for count in (len(possible),n+int(offset>0)):
                lo,hi = bounds(dict(prompt_tokens=64+offset,tokens=n-1,capped=False,forwards=count))
                assert set(lo)==set(hi)==possible
                assert sum(lo.values())<=count<=sum(hi.values())


def test_limits_with_every_feasible_pair():
    sample = []
    for n,offset in ((9,3),(12,4)):
        item = dict(prompt_tokens=64+offset,tokens=n,capped=True,forwards=7)
        lo,hi = bounds(item)
        options = [dict(zip(lo,group,strict=True)) for group in product(*(range(lo[k],hi[k]+1) for k in lo))
                   if sum(group)==item['forwards']]
        assert options
        sample.append([dict(lo=lo,hi=hi,exact=x,f=item['forwards']) for x in options])
    for group in product(*sample):
        out = together(group)
        assert out['min']<=out['exact']<=out['max']


def test_archived_calls():
    for stage_name,total,physical in [('s49_fastcpu',2860,990),('s49_paired',2600,925),
                                     ('s60_paired',2464,None)]:
        row = archive(stage_name)
        assert row['batches']['1']['max_calls']==row['batches']['1']['min_calls']==total
        assert row['batches']['4'].get('exact_calls')==physical
