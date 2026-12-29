from ctypes.util import find_library
import shutil

import numpy as np
import pytest

from wassermark.lexical_pivot import sample_key
from .library import Packed
from .public import Panel

NATIVE = bool(find_library('sodium') and shutil.which("cc"))
PROFILES = [False, True] if NATIVE else [False]


@pytest.mark.parametrize("native", PROFILES)
def test_exact_production_values(native):
    rows = [("a",0), ("пример",151642), ("# нет",1), ("one two",127), ("p " + "ли"*80,11001)]
    rng = np.random.default_rng(6892)
    keys = [rng.bytes(32) for i in range(7)]
    stored = Packed(rows)
    expected = [[sample_key(k)((a,(h,))) for k in keys] for a,h in rows]
    assert np.array_equal(stored.evaluate(keys,native=native),expected)
    assert Packed([]).evaluate(keys,native=native).shape == (0,len(keys))
    for wrong in ([],[b"abc"]):
        with pytest.raises(ValueError):
            stored.evaluate(wrong,native=native)


@pytest.mark.parametrize("native", PROFILES)
def test_full_triplets(native):
    docs = ["ag bh cj ag bt ag bt bw ab ac ag", "bh bx bh cj ag ab cx bw ac ag af", "ag bh "*8]
    head = lambda t:ord(t[0])
    for common in ({("ag",98),("bh",99),("ab",99)},set()):
        panel = Panel(docs,head,common)
        rows = panel.scores([3,5,7],native,True)
        assert np.array_equal(rows["max"][0],rows["first"][0])
        assert np.array_equal(rows["max"][0],rows["H"][0])
        if not common:
            for mode in ("mask","first","split","max"):
                for x,y in zip(rows[mode],rows["H"],strict=True):
                    assert np.array_equal(x,y)
