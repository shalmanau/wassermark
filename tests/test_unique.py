"""Small direct checks for the R2 two-candidate audit. No model or corpus download."""
import itertools

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

from research.walsh_clock.unique import Two, release, scan, strongest
from wassermark.prose_payload import ProsePayload
from wassermark.walsh_clock import Decoding, tail


def pair(p=1., second=1., *, guess=0, tied=1):
    return Two(Decoding(guess,p,tied,16,16),second)


def test_two_families_or_two_numbers():
    cases = {0:pair(), 8:pair(.00002,.002,guess=219), 16:pair()}
    assert release(cases,.01) == ((8,219),None,True,False)
    assert release(cases,.001) == ((8,219),(8,219),False,False)
    cases[0] = pair(.00008)
    assert release(cases,.001) == ((8,219),None,False,True)
    cases[8] = pair(.00008,.00008,tied=2)
    assert release(cases,.001) == (None,None,True,True)
    cases[8] = pair()
    assert release(cases,.001) == ((0,None),(0,None),False,False)
    cases[0] = pair()
    cases[16] = pair(.00008,guess=0)
    assert release(cases,.001) == ((16,0),(16,0),False,False)


def test_compare_every_candidate():
    rng = np.random.default_rng(5501)
    for count in (256, 65536):
        for tied in (False,True):
            values = rng.integers(30,100,size=count)
            values[3] = 550
            values[71] = 550 if tied else 530
            out = strongest(values,16,10)
            # Sort all adjusted p-values directly, retaining equal maxima.
            all_p = sorted(min(1.,count*tail(16,int(x))) for x in values)
            assert [out.winner.p, out.second_p] == all_p[:2]
            assert out.winner.tied == 1+int(tied)


def test_affine_conditioning_small_alphabet():
    # One row, two output bits, two message bits. Exhaustive conditional law.
    for a,b,y in itertools.product(range(4),repeat=3):
        if a==b:
            continue
        count = np.zeros(4,dtype=int)
        for mask in itertools.product(range(4),repeat=2):
            def image(message):
                return sum(((message&m).bit_count()&1)<<j for j,m in enumerate(mask))
            x = y^image(a)
            count[x^image(b)] += 1
        assert count.tolist()==[4]*4


def test_same_best_as_joint_reader():
    tok = Tokenizer(models.WordLevel({'<unk>':0,'red':1,'blue':2},unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    reader = ProsePayload(tok,bytes(range(32)))
    for text in ('','red blue','red BLUE '*30):
        result = scan(reader,text)
        assert {k:v.winner for k,v in result.items()}==reader.candidates(text)
