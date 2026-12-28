"""Blind assignment, cached gamma scores and equal handling of edited controls."""
from types import SimpleNamespace
import numpy as np
import pytest

pytest.importorskip('torch')
pytest.importorskip('transformers', minversion='4.57.6')

from research.certmark import blind, evaluate as audit
from research.certmark.channel import Reader, WIDTHS, domain
from research.walsh_clock.r2s import secret
from wassermark.local_race import LocalRace
from wassermark.prose_payload import ProsePayload
from wassermark.walsh_clock import Decoding


class Alphabet:
    def encode(self,text,**kwargs):
        return SimpleNamespace(ids=[ord(t) for t in text])

    def decode(self,ids,**kwargs):
        return ''.join(chr(t) for t in ids)


def test_packet_roundtrip_and_shape(tmp_path):
    questions = [dict(prompt='neutral',support='fixed',answer='ok')]*6
    rows = {k:dict(text='anonymous '+str(j)) for j,k in enumerate(sum(blind.permutations(),[]))}
    p = tmp_path/'grades.txt'
    blind.packet(questions,rows,tmp_path)
    for i in range(6):
        lines = (tmp_path/f'{i+1:02}.txt').read_text().splitlines()
        assert len(lines)==10
        assert all(lines[j+2]==f'{j+1} anonymous {8*i+j}' for j in range(8))
    p.write_text(('112 012 220 222 121 220 210 002\n')*6)
    assert set(blind.ratings(p)) == set(rows)
    p.write_text('212\n')
    with pytest.raises(ValueError):
        blind.ratings(p)


def test_lexical_and_native_views():
    key = 3461
    text = 'A B C D E F G H I'
    tokenizer = Alphabet()
    local = LocalRace(tokenizer,secret(key))
    assert audit.presence(local,text) == ProsePayload(tokenizer,secret(key)).candidates(text)[0]
    readers = {b:Reader(domain(key,b),b) for b in WIDTHS}
    trial = dict(text=text,ids=tokenizer.encode(text).ids,channel='raw',arm='raw8',bits=8,payload=217)
    observed = audit.assess(trial,'220',local,readers)
    scores = observed['scores']
    assert scores['native_known'] == scores['display_known']
    assert scores['bits']['1.0']['forced']['bits'] == 40
    assert scores['native_bits']['1.0']['clean']['bits'] == 8
    for level in ('0.01','0.001'):
        joint = scores['joint'][level]
        assert joint['typed']==joint['clean'] and joint['forced']['n']==5
        assert joint['clean']['strict_right']==joint['clean']['right']
    assert observed['strict'] and not observed['rich']


def test_modes_and_ties():
    candidates = {b:Decoding(0,1.,1,14,14) for b in (0,8,16)}
    candidates[8] = Decoding(101,1e-5,1,14,14)
    assert audit.classify(candidates,8,101,.01,False)==('right','none')
    assert audit.classify(candidates,16,101,.01,False)==('wrong','wrong_mode')
    assert audit.classify(candidates,8,102,.01,False)==('wrong','wrong_number')
    assert audit.classify(candidates,0,None,.01,True)==('false','8')
    candidates[16] = Decoding(101,1e-5,1,14,14)
    assert audit.classify(candidates,8,101,.01,False)==('silent','none')
