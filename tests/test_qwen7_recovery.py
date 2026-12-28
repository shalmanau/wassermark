"""Reconcile a synthetic two-session recovery, without loading real weights."""
from copy import deepcopy
import json

import pytest

from research.qwen7.pilot import remaining, resume_counts
from research.qwen7.recovery import merge_meta, read_prefix, release_only
from research.walsh_clock.r2s import FROZEN


def state(na,nf):
    return dict(data=FROZEN,metadata='meta',sha256={},incomplete_bytes=dict(ar=0,fast=0),
                completed={'ar':na,'fast':nf})


def trial(n,peak=14):
    return dict(n=n,forwards=n,devices=[dict(peak=peak),dict(peak=peak+1)],
                cleared=[dict(allocated=0)]*2,revision='same',weights=[4,5])


def test_skip_prefix_preserves_trial_schedule():
    rows=list(range(6))
    original=list(remaining(rows,0))
    assert len(set(original))==len(original)==30
    for n in range(31):
        assert list(remaining(rows,n))==original[n:]
    for pair in [(0,0),(20,1),(-1,0),(31,0),(30,30)]:
        with pytest.raises(ValueError):
            resume_counts(state(*pair))
    assert resume_counts(state(30,8))=={'ar':30,'fast':8}


def test_final_fragment_only(tmp_path):
    p=tmp_path/'records.jsonl'
    p.write_bytes(b'{"x":1}\n{"y":')
    rows,raw,n=read_prefix(p)
    assert rows==[dict(x=1)] and raw==b'{"x":1}\n' and n==5
    p.write_bytes(b'{"x":1}')
    assert read_prefix(p)==([dict(x=1)],b'{"x":1}\n',0)
    p.write_bytes(b'{"x":1}\n{"y":\n')
    with pytest.raises(ValueError):
        read_prefix(p)


def test_separated_recovery_and_last_telemetry():
    manifest=state(30,8)
    first=dict(models=dict(ar=trial(30),fast=trial(8)),elapsed_s=9)
    last=dict(models=dict(fast=trial(22,16)),resume=manifest,elapsed_s=15)
    records={f:b'{"forwards":2}\n'*30 for f in ('ar','fast')}
    merged=merge_meta(first,last,manifest,records)
    assert [s['elapsed_s'] for s in merged['sessions']]==[9,15]
    assert 'elapsed_s' not in merged and merged['models']['fast']['forwards']==60
    assert merged['models']['fast']['devices']==[dict(peak=16),dict(peak=17)]
    changed=deepcopy(last)
    changed['models']['fast']['revision']='wrong'
    with pytest.raises(ValueError):
        merge_meta(first,changed,manifest,records)
    changed=deepcopy(first)
    changed['models']['fast']=trial(29)
    del changed['models']['fast']['cleared']
    recovered=release_only(changed,state(30,30),records)
    assert recovered['recovery']['released_unknown']==['fast']
    assert recovered['models']['fast']['partial_telemetry']
    assert recovered['models']['fast']['forwards']==60
