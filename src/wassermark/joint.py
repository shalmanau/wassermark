"""Combine independent watermark channels with preassigned global test weights.

No part of the proof presumes independence BETWEEN channels. The input must be
fixed before fresh key material is drawn. Fixed deployments need extra checks.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from scipy.special import gammaincc
from .exp_scan import detect as scan
from .local_race import LocalRace
from .projected_race import ProjectedRace
from .robust_words import RobustWords, ALPHA as EDIT_ALPHA
from .wordcode import ALPHA as LEGACY_ALPHA, MIN_WORDS, WordCode, alternatives
from .live_mark import material, MarkError

EDITOR = EDIT_ALPHA/.01
LEGACY = LEGACY_ALPHA/.01


@dataclass(frozen=True)
class Evidence:
    p: float
    number: int | None
    rule: str


def normalize(evidence, weight):
    if not 0 < weight <= 1:
        raise ValueError('bad test weight')
    return Evidence(min(1.,evidence.p/weight),evidence.number,evidence.rule)


def combine(items, *, legacy=False, positional_scan=True):
    """Fixed weights. Give priority to a validated editor code at 1%."""
    score=normalize(items['editor'],EDITOR)
    old=normalize(items['legacy'],LEGACY) if legacy else None
    names=(('scan','scan_bit') if positional_scan else ('abs','abs_bit'))+('local','local_bit')
    w=(1-EDITOR-(LEGACY if legacy else 0))/len(names)
    winner=min((normalize(items[k],w) for k in names),key=lambda e:e.p)
    if old is not None and old.p<=.01:
        winner=Evidence(min(winner.p,old.p),old.number,old.rule)
    if score.p<=.01:
        winner=Evidence(min(winner.p,score.p),score.number,score.rule)
    return winner


def simple(reader,text,marker,label):
    d=reader.detect(text)
    if marker:
        p=float(gammaincc(d['units'],d['s1'])) if d['units'] and d['count']>=MIN_WORDS else 1.
        return Evidence(p,None,label)
    return Evidence(d['p'],d['guess'],label)


class JointReader:
    def __init__(self,editor,absolute,binary,local,local_binary,legacy=None):
        self.editor=editor
        self.absolute=absolute
        self.binary=binary
        self.local=local
        self.local_binary=local_binary
        self.legacy=legacy

    @classmethod
    def load(cls,tokenizer,root):
        root=Path(root)
        def read(name):
            return material(root/(name+'.wmkey'),32)
        return cls(RobustWords.load(root),
                   ProjectedRace(tokenizer,read('presence-v1')),
                   ProjectedRace(tokenizer,read('binary-v1')),
                   LocalRace(tokenizer,read('local-presence-v1')),
                   LocalRace(tokenizer,read('local-binary-v1')))

    def reader(self,number,*,family="ar"):
        if number is not None and (type(number) is not int or number not in (0,1)):
            raise MarkError('Для обычного ответа доступен один бит или метка без данных.')
        # Fast P8d-L has not passed the shared threshold for local generation.
        # Old positional keys are still read for either family.
        if family=='fast':
            return self.absolute if number is None else self.binary
        if family not in ('ar','ar4'):
            raise ValueError('unsupported family')
        return self.local if number is None else self.local_binary

    def assess(self,text,*,controls=False):
        result=self.editor.detect(text)
        one=scan(self.absolute,text,presence=True)
        two=scan(self.binary,text)
        scores=dict(editor=Evidence(result['p'],result['number'],'robust_words'),
                    scan=Evidence(one.p,None,'scan'),
                    scan_bit=Evidence(two.p,two.guess,'scan_bit'),
                    local=simple(self.local,text,True,'local'),
                    local_bit=simple(self.local_binary,text,False,'local_bit'))
        if controls:
            if not isinstance(self.legacy,WordCode):
                raise ValueError('control requested without historical code')
            old=self.legacy.detect(text)
            scores.update(legacy=Evidence(LEGACY_ALPHA if old['detected'] else 1.,
                                   old['number'],'legacy'),
                          abs=Evidence(one.p_abs,None,'abs'),
                          abs_bit=simple(self.binary,text,False,'abs_bit'))
        return scores,result['count'],one.n

    def detect(self,text):
        items,n,units=self.assess(text)
        winner=combine(items)
        # p tests global presence. A validated editor message has priority
        # at the operating point, even when another test has a smaller tail.
        message_p=(normalize(items['editor'],EDITOR).p if winner.rule=='robust_words'
                   else winner.p)
        return dict(channel='words' if winner.rule=='robust_words' else 'tokens',
                    count=n,units=units,number=winner.number if winner.p<=.01 else None,
                    rule=winner.rule,detected=winner.p<=.01,p=winner.p,alpha=.01,
                    rule_p=message_p)

    def embed(self,text,number):
        output,_=self.editor.mark(text,alternatives(text),number)
        result=self.detect(output)
        if not result['detected'] or result['number']!=number or result['rule']!='robust_words':
            raise MarkError('Проверка выбранной метки не прошла.')
        return output,result
