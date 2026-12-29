"""One fixed three-way reader with a 2x8 full message branch. No score pooling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from research.certmark import blind, channel, evaluate as audit, speed, split
from research.grounded_prose import evaluate as r3
from research.joint_payload.negative import load
from research.walsh_clock.r2s import secret
from wassermark.local_race import LocalRace
from wassermark.walsh_clock import Decoding

SOURCE = Path(__file__).with_name('results.json')
SPLIT_ARMS = ('raw16','words16')


class TwoByte:
    """Drop-in adapter for the fixed 16-bit decision in the R3 reader."""
    def __init__(self,key,engine):
        self.core = split.ChunkReader(key,8,engine)

    def evaluate(self,ids,word_count,*,cache=None,verify=False):
        score,n = self.core.evaluate(ids,verify=verify)
        result = split.summarize(score,n,word_count)
        tied = 2 if result['tie'] else 1
        used = result['events']
        d = Decoding(result['guess'],result['main'],tied,used,used)
        return channel.Result(d,result['author'])


def reconcile(tok,data,folder,grades,prior,reference):
    questions,rows,sums,meta = blind.records(tok,data,folder,two_bytes=True)
    label = blind.ratings(grades,two_bytes=True)
    check = blind.r3.check
    check(set(label)==set(rows),'incorrect grade map')
    blind.packet(questions,rows,grades.parent,two_bytes=True,check_only=True)
    _,old,proof,old_meta = blind.records(tok,data,prior)
    original = json.loads(SOURCE.read_text())
    check(proof==original['inputs'] and old_meta==original['session'],'CertMark controls changed')
    _,earlier,digests,session = blind.r3.records(tok,data,reference)
    controls = json.loads(audit.R3_RESULTS.read_text())
    check(digests==controls['inputs'] and session==controls['session'],'R3 controls changed')
    for f in r3.MODELS:
        for name in ('revision','weights','tensors','cache','family','name'):
            check(meta['models'][f][name]==old_meta['models'][f][name]==session['models'][f][name],
                  'inconsistent network profile')
        for a in ('plain','local','raw8','words8'):
            source = controls if a in ('plain','local') else original
            trial = earlier if a in ('plain','local') else old
            for i,g in enumerate(source['models'][f][a]['grades']):
                k = f,a,i
                label[k],rows[k] = g,trial[k]
        for a in SPLIT_ARMS:
            for i in range(6):
                k = f,a,i
                check(all(rows[k][p]==old[k][p] for p in
                    ('model','source','arm','seed','key','payload','bits','parameter','prompt_tokens')),
                    'different controls or message')
    proof = dict(data=r3.digest(data),inputs=sums,session=meta,grades_sha256=r3.digest(grades),
                 reference=digests,prior=proof,prior_grades_sha256=original['grades_sha256'],
                 r3_grades_sha256=controls['grades_sha256'])
    return rows,label,proof


def summarize(rows,grades,tok,engine):
    local = {k:LocalRace(tok,secret(k)) for k in r3.KEYS}
    readers = {k:{8:channel.Reader(channel.domain(k,8),8),
                  16:TwoByte(channel.domain(k,16),engine)} for k in r3.KEYS}
    results = {}
    for family in r3.MODELS:
        group = results[family] = {}
        for arm in ('plain','local','raw8','words8','raw16','words16'):
            ordered = [(family,arm,i) for i in range(6)]
            batch = [rows[k] for k in ordered]
            stats = [audit.assess(r,grades[k],local[r['key']],readers[r['key']])
                     for k,r in zip(ordered,batch,strict=True)]
            result = group[arm] = r3.combine(stats)
            result['telemetry'] = r3.telemetry(batch)
            if arm not in ('plain','local'):
                result['alignment'] = {name:(sum(r[name] for r in batch)
                        if batch[0][name] is not None else None) for name in
                        ('off_prefix','aligned','skipped','repeated','single','aligned_native')}
                decisions = result['scores']['joint']['0.01']
                result['pass'] = r3.gate(result['strict'],group['plain']['strict'],
                                         decisions['clean'],decisions['forced'])
            print(family,arm,result['strict'],result.get('pass'),flush=True)
    return results


def run(tok,data,folder,grades,prior,reference,out):
    rows,label,report = reconcile(tok,data,folder,grades,prior,reference)
    with tempfile.TemporaryDirectory() as tmp:
        report['models'] = summarize(rows,label,load(tok),speed.compile_cpp(tmp))
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tok','data','folder','grades','prior','reference','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
