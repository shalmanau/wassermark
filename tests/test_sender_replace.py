import os
import math

import numpy as np
import pytest
from scipy.special import gammaincc

from research.sender_check.replacement import (
    ReplacementCheck, inspect, lower, upper, _changes, GAMMA, SCALE, CAP)
from wassermark.prose_payload import ProsePayload
from wassermark.walsh_clock import scores, LAW
from wassermark.walsh_local import cell
from wassermark.wordcode import words


def test_outward_readers():
    for n in (1,8,90,256,512):
        for x in (.02,1.,7.,100.,512.,630.):
            s = int(SCALE*x)
            assert lower(n,s,0)<=gammaincc(n,s/SCALE)<=upper(n,s,0)
        for t in (1,n*15,n*19,n*23):
            p = min(1.,256*LAW.sf(n,t))
            assert lower(n,t,8)<=p<=upper(n,t,8)
    assert GAMMA/SCALE>-math.log(2.**-53)


def test_group_bound():
    field = ProsePayload(None,bytes(32)).encoders[8]
    succ = [1,1,7,9]
    first = np.array([0,2,2,3])
    dropped = np.array([0,0,2,1])
    delta = _changes(field,9,succ,first,dropped,4)
    for i,(f,d) in enumerate(zip(first,dropped,strict=True)):
        def v(e):
            hist = {cell((9,h+e-d),succ[h]):1 for h in range(f,len(succ))}
            return scores(*field.tables(hist),8)
        for j in range(4):
            q = v(j+1)-v(0)
            assert np.array_equal(q,delta[i,j,:256])
            assert max(q)==delta[i,j,256]


def verify(packet, reader, text, i, bits, value):
    units = reader.local.ids(text)
    k = len(units) - len(packet.ids) + packet.ends[i]-packet.starts[i]
    if k>packet.groups.low.shape[1]:
        return 0
    assert k>=1
    row = (i,k-1)
    assert len(units)==packet.groups.units[row]
    events = list(zip(reader.local.addresses(units),units,strict=True))
    gamma = math.fsum(-math.log1p(-reader.local.uniform(a,t)) for a,t in events)
    hist = {cell(a,t):1 for a,t in events}
    data = {}
    if bits==0:
        actual = gamma*SCALE
    else:
        data[0] = gamma*SCALE
    for b,f in reader.encoders.items():
        spectrum = scores(*f.tables(hist),b)
        if b==bits:
            actual = int(spectrum[value])
            spectrum[value] = -1
        data[b] = int(max(spectrum))
    assert packet.groups.low[row]<=actual
    for b,x in data.items():
        assert x <= packet.groups.high[b][row] <= packet.broad.high[b][row]
    if k==1 and units[packet.starts[i]] not in packet.ids[packet.ends[i]:-1]:
        assert packet.fresh.low[row]<=actual
        for b,x in data.items():
            assert x <= packet.fresh.high[b][row]
    return 1


@pytest.mark.skipif("WM_QWEN_TOKENIZER" not in os.environ, reason="external tokenizer not configured")
def test_actual_reader():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.environ["WM_QWEN_TOKENIZER"])
    reader = ProsePayload(tok,bytes(32))
    checker = ReplacementCheck(reader)
    text = "the cat and the cat и кот и кот и корм вода и корм"
    terms = words(text)
    for bits,value in ((0,None),(8,217),(16,6765)):
        packet = checker.envelope(text,bits,value,k=4)
        checks = 0
        for j in (0,1,5,8,len(terms)-1):
            for token in ("the","water","cat","и","кот","вода","водой","быстрейший"):
                trial = " ".join(terms[:j]+[token]+terms[j+1:])
                checks += verify(packet,reader,trial,j,bits,value)
        assert checks>=30
        assert np.all(inspect(packet.broad,bits)[1]<=inspect(packet.groups,bits)[1])
        assert all(p>=0 and 0<=stage<=3 for p,stage in checker.finite(packet,1,bits,value))


def test_bad_profiles():
    with pytest.raises(TypeError):
        ReplacementCheck(object())


@pytest.mark.skipif("WM_QWEN_TOKENIZER" not in os.environ, reason="external tokenizer not configured")
def test_checked_word_limits():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.environ["WM_QWEN_TOKENIZER"])
    checker = ReplacementCheck(ProsePayload(tok,bytes(32)))
    assert checker.certify("too short to certify",8,123)=={}
    with pytest.raises(ValueError):
        checker.certify("test "*530,0,None)
    with pytest.raises(ValueError):
        checker.certify("eight words are not the only required feature",8,256)
    with pytest.raises(ValueError):
        checker.certify("eight words are not the only required feature",0,None,k=7)
