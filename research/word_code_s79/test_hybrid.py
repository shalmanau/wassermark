from itertools import product

import pytest

from .codec import words
from .hybrid import ByteBook, ByteStrict, Hybrid
from .test_codec import exhaustive, toy


@pytest.mark.parametrize("r,profile",tuple(product((3,7),("equal","short","byte"))))
def test_hybrid(r,profile):
    rows=toy()
    b=Hybrid(87,r=r,weights=profile,shift=0)
    assert 100*len(b.ids)*(r+1)==b.p
    obs=exhaustive(b,rows,4)
    for value in (0,255) if profile=="byte" else ("mark","h","ё","zz"):
        start,width=b.bands[value]
        shifts={b._sub(t,x) for t in b._targets(start,width) for x in obs}
        sender=Hybrid(87,r=r,weights=profile,shift=min(shifts))
        job=sender.analyze(rows,value,4)
        assert job.fractions[width]==len(shifts)
        t=job.result
        assert (t.edits,t.path)==min(obs[x] for x in sender._targets(start,width) if x in obs)
        seq=words(t.text)
        assert sender.decode(seq)==value
        assert sum(b.sensitive(i) for i in range(len(seq)))<=len(seq)//5
        for i in range(len(seq)):
            if not b.sensitive(i):
                assert sender.decode(seq[:i]+["другое"]+seq[i+1:])==value


@pytest.mark.parametrize("mode",["grid","adaptive","dense","strict"])
def test_known_byte(mode):
    rows=toy()
    def init(shift):
        if mode=="strict":
            return ByteStrict(11,shift=shift)
        return ByteBook(11,mode=mode,shift=shift)
    b=init(0)
    z=min(exhaustive(b,rows,5))
    for value in (0,1,100,255):
        t=b._targets(value,1)
        sender=init(b._sub(t[0],z))
        answer=sender.write(rows,value,5)
        assert sender.read(answer.text)==value
    assert len(b.ids)==256
    assert "h" not in b.bands
