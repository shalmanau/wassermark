import pytest

from .bench import strict_coverage
from .strict import Strict
from .test_codec import exhaustive, toy


@pytest.mark.parametrize("weights",["equal","short"])
def test_strict_coverage(weights):
    for seed in (79,150):
        b=Strict(seed,weights=weights)
        rows=toy(seed=seed)
        vals=exhaustive(b,rows,4)
        counts=strict_coverage(b,rows,4)
        for value in ("mark","h","ё","zz"):
            start,width=b.bands[value]
            all_shifts={q^z for q in vals for z in b.centers[start:start+width]}
            assert len(all_shifts)==counts[width]
        assert all(start%width==0 for start,width in b.bands.values())
