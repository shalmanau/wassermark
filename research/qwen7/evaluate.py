"""Reconcile, truncate and score R2 without choosing among prefixes."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import time

import numpy as np
from scipy.special import gammaincc

from research.clock_race.controls import AdjacentRace
from research.paired_prose.evaluate import quality, variants
from research.qwen7.blind import ratings
from research.qwen7.records import ARMS, FAMILIES, load
from research.qwen7.segmentation import finished, frames
from research.walsh_clock.answers import ALPHAS, candidate, check, digest, READERS
from research.walsh_clock.r2s import secret
from wassermark.local_race import LocalRace
from wassermark.prose_payload import select
from wassermark.walsh_clock import Decoding
from wassermark.walsh_local import PayloadReader, automatic
from wassermark.wordcode import MIN_WORDS, words


@dataclass(frozen=True)
class Decision:
    p: float
    right: bool
    tied: bool = False
    correct_bits: int | None = None

    def accepted(self, level):
        return self.p<=level

    def correct(self, level):
        return self.right and self.accepted(level)


class Reader:
    def __init__(self,tok,row):
        key = secret(row['key'])
        self.arm = row['arm']
        self.bits = row.get('bits',0)
        self.value = row.get('payload')
        self.reader = LocalRace(tok,key)
        self.adjacent = AdjacentRace(key,np.random.default_rng(42))
        self.payload = PayloadReader(tok,key)
        self.cached = {}

    def _scores(self,text):
        event = self.reader.detect(text)
        n = event['units']
        eligible = event['count']>=MIN_WORDS and n>0
        p = float(gammaincc(n,event['s1'])) if eligible else 1.
        arm = self.arm
        out = {}
        if arm in ('local','plain'):
            out['local'] = Decision(p,arm=='local')
        if arm in ('clockmark','plain'):
            adjacent = self.adjacent.detect(self.reader.ids(text))
            for name in ('direction','energy'):
                out[name] = Decision(adjacent[name] if eligible else 1.,arm=='clockmark')
        if arm!='clockmark':
            full = arm!='local'
            c = self.payload.candidates(text, None if full else 'local')
            trials = {b:c['local',b] for b in (8,16)}
            trials[0] = Decoding(0,p,1,n,n)
            proposal = select(trials,alpha=max(ALPHAS))
            match = arm!='plain' and (proposal.bits,proposal.value)==(self.bits,self.value)
            out['joint'] = Decision(proposal.p if proposal.detected else 1., match and proposal.detected,
                                     proposal.reason=='tie')
            if arm=='plain':
                out['auto'] = Decision(automatic(c).p,False)
            elif self.bits:
                target = ('local',self.bits,self.value)
                for mode in READERS:
                    mark = candidate(c,*target[:2],mode)
                    bits = (self.bits-(mark.tag[2]^self.value).bit_count()) if mode=='declared' else None
                    out[mode] = Decision(mark.p,mark.tag==target,mark.tied,bits)
        return out

    def __call__(self,text):
        if text not in self.cached:
            self.cached[text] = self._scores(text)
        return self.cached[text]


def score_slice(slice_,reader,q,*,edits):
    text = slice_.text
    traits = quality(text,q)
    traits['complete'] = traits['complete'] and not slice_.incomplete_utf8
    formally = finished(text) and not slice_.incomplete_utf8
    traits.update(ended=formally, incomplete=not formally, capped=slice_.capped,
                  capped_incomplete=slice_.capped and not formally,
                  uncapped_incomplete=not slice_.capped and not formally,
                  removed=slice_.removed, damaged=slice_.incomplete_utf8,
                  short=len(words(text))<MIN_WORDS, units=len(reader.reader.ids(text)))
    trials = {}
    start = time.process_time_ns()
    trials['clean'] = reader(text)
    elapsed = (time.process_time_ns()-start)/1.e6
    if edits:
        n = traits['units']
        for k, variant in variants(text,reader.reader):
            if k.startswith('forced_') and traits['words']:
                check(len(reader.reader.ids(variant))!=n,'No token length change')
            trials[k] = reader(variant)
        check(len(trials)==22 and trials['clean']==trials['typed'], 'Edit suite mismatch')
    return dict(shape=traits,trials=trials,ms=elapsed)


def outcomes(items, method, bits):
    # The reference on an edited view is its clean text. For a truncated slice
    # compare with the full clean answer, never choose the better of the two.
    n = len(items)
    result = dict(n=n,ties=sum(x.tied for x,_,_ in items))
    if method in READERS and bits:
        result.update(raw_exact=sum(x.right for x,_,_ in items))
        if method=='declared':
            result.update(bits=n*bits,correct_bits=sum(x.correct_bits for x,_,_ in items))
    for alpha in ALPHAS:
        accepted = sum(x.accepted(alpha) for x,_,_ in items)
        correct = sum(x.correct(alpha) for x,_,_ in items)
        baseline = sum(y.correct(alpha) for _,y,_ in items)
        retained = sum(x.correct(alpha) and y.correct(alpha) for x,y,_ in items)
        m = dict(accepted=accepted, correct=correct, wrong=accepted-correct, refused=n-accepted,
                 started=baseline,retained=retained)
        if all(z is not None for _,_,z in items):
            m['strict_correct'] = sum(x.correct(alpha) and z.startswith('22') for x,_,z in items)
            m['facts_correct'] = sum(x.correct(alpha) and z[0]=='2' for x,_,z in items)
            m['language_correct'] = sum(x.correct(alpha) and z[1]=='2' for x,_,z in items)
            m['detailed_correct'] = sum(x.correct(alpha) and z=='222' for x,_,z in items)
        result[str(alpha)] = m
    return result


def summarize(evaluated, labels, frame, bits):
    samples = [v[frame] for v in evaluated]
    shape = {k:sum(s['shape'][k] for s in samples)
             for k in samples[0]['shape'] if k!='common'}
    shape['n'] = len(samples)
    shape['mean_shared'] = statistics.mean(s['shape']['common'] for s in samples)
    table = defaultdict(lambda:defaultdict(list))
    for i,entry in enumerate(samples):
        for name, result in entry['trials'].items():
            for method,decision in result.items():
                reference = evaluated[i]['full']['trials']['clean'][method]
                prior = labels[i] if frame=='full' and name=='clean' else None
                table[method][name.split('_')[0]].append((decision,reference,prior))
    grouped = {m:{k:outcomes(v,m,bits) for k,v in views.items()} for m,views in table.items()}
    z = dict(shape=shape,scores=grouped)
    if frame=='full':
        z['median_bundle_ms'] = statistics.median(s['ms'] for s in samples)
        if all(label is not None for label in labels):
            z['quality'] = dict(strict=sum(s.startswith('22') for s in labels),
                               detailed=labels.count('222'), facts=sum(s[0]=='2' for s in labels),
                               language=sum(s[1]=='2' for s in labels), explanation=sum(s[2]=='2' for s in labels))
    return z


def time_usage(records):
    result = {}
    for key in ('forwards','seconds','sampler','tokens','decisions','unavailable','raced','aligned'):
        values = [r.get(key) for r in records]
        result[key] = sum(values) if all(x is not None for x in values) else None
    result['ms_per_bpe'] = 1.e3*result['seconds']/max(result['tokens'],1)
    result['nats_per_decision'] = sum(r['entropy']*r['decisions'] for r in records)/max(result['decisions'],1)
    return result


def gates(groups,arm):
    anchor, sample = groups['plain']['full'], groups[arm]['full']
    shape, b = sample['shape'], anchor['shape']
    scores = sample['scores']
    conditions = {name:shape[name]>=max(4,b[name]-1) for name in ('complete','answer')}
    if 'quality' in sample:
        conditions['strict'] = sample['quality']['strict']>=max(3,anchor['quality']['strict']-1)
    if arm in ('local','clockmark'):
        stats = scores['local' if arm=='local' else 'direction']
        conditions.update(clean=stats['clean']['0.01']['correct']>=4,
                          forced=stats['forced']['0.01']['correct']>=18)
    elif arm in ('local8','local16'):
        clean, forced = (scores['auto'][k]['0.01'] for k in ('clean','forced'))
        conditions.update(raw=scores['declared']['clean']['raw_exact']>=4,
                          clean=clean['correct']>=3, forced=forced['correct']>=12,
                          no_wrong=clean['wrong']==0, few_wrong=forced['wrong']<=1)
    overhead = groups[arm]['budget']['ms_per_bpe']/groups['plain']['budget']['ms_per_bpe']-1
    return dict(passed=bool(all(conditions.values())) if 'strict' in conditions else None,
                requires_profile=overhead>.15, overhead=overhead, conditions=conditions)


def old_scores(path):
    report = json.loads(path.read_text())
    return {(family,arm,i):score for family in FAMILIES for arm in ARMS for i,score in
            enumerate(report['results'][family+'-long-'+arm]['scores'])}


def run(tokenizer,data,folder,out,*,r2l=None,grades=None):
    tok, questions, records, spec = load(tokenizer,data,folder,r2l)
    if r2l is not None:
        if grades is not None:
            raise ValueError('Use the previously committed R2 grades for 1.5B')
        grades = Path(__file__).resolve().parents[1]/'length/quality.json'
        labels = old_scores(grades)
    else:
        labels = ratings(grades) if grades is not None else {}
    if grades:
        spec['sha256']['quality'] = digest(grades)
    result = dict(spec,groups={})
    for family in FAMILIES:
        groups = result['groups'][family] = {}
        for arm in ARMS:
            samples, scores, rows = [],[],[]
            for i, q in enumerate(questions):
                row = records[family,arm,i]
                reader = Reader(tok,row)
                slices = {key:score_slice(part,reader,q,edits=(r2l is None and key=='full'))
                          for key,part in frames(tok,row['ids'],spec['limit'])}
                samples.append(slices)
                scores.append(labels.get((family,arm,i)))
                rows.append(row)
            width = rows[0].get('bits',0)
            methods = {k:summarize(samples,scores,k,width) for k in samples[0]}
            methods['budget'] = time_usage(rows)
            groups[arm] = methods
            print(family,arm,'checked',flush=True)
        if r2l is None:
            for arm in ARMS:
                groups[arm]['gate'] = gates(groups,arm)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer','data','folder','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--r2l',type=Path)
    p.add_argument('--grades',type=Path)
    run(**vars(p.parse_args()))
