"""Independent checks for the fixed S9b synchronization rules."""
from itertools import combinations, product
from random import Random

import pytest

from wassermark.word_payload import BinaryBasis, Pair, _indices
from .reader import Sync, perturbations, budget, volume

KEY = Random(541170).randbytes(38)


def reference_errors(reader, n, t):
    """Build all full repairs without using the packed S9 error table."""
    g = min(n, reader.cap)
    table = {0: 0}
    if t:
        for i in range(g):
            for z in range(1, 32):
                d = reader.base.column(i, z)
                table[d & reader.base.tag] = d
        if t == 2:
            for i, j in combinations(range(g), 2):
                for a, b in product(range(1, 32), repeat=2):
                    d = reader.base.column(i, a) ^ reader.base.column(j, b)
                    table[d & reader.base.tag] = d
    assert len(table) == volume(g, t)
    return table


def reference(reader, seq, tables, offset):
    """Every hypothetical sequence including all 32 missing symbols."""
    m = len(seq)
    out = set()

    def try_seq(x, errors):
        raw = reader.base.observation(x) ^ offset
        delta = errors.get(raw & reader.base.tag)
        if delta is not None:
            v = (raw ^ delta) >> reader.base.header
            if v & 1 and (v >> 1) <= 65535:
                out.add(v)
            elif not v & 1:
                v %= 1 << (reader.base.short-reader.base.header)
                if (v >> 1) <= 256:
                    out.add(v)

    if reader.admissible(m):
        try_seq(seq, tables[0])
    if reader.admissible(m+1):
        for j, z in product(range(m+1), range(32)):
            try_seq(seq[:j] + (z,) + seq[j:], tables[1])
    if reader.admissible(m-1):
        for j in range(m):
            try_seq(seq[:j] + seq[j+1:], tables[2])
    return -2 if len(out) > 1 else next(iter(out), -1)


@pytest.mark.parametrize("protection", ["one", "two"])
@pytest.mark.parametrize("family", ["grouped", "wider", "known"])
def test_reference(protection, family):
    r = Sync(KEY, protection=protection, family=family)
    rng = Random(541171)
    for m in ((20, 21, 22) if r.known else (r.cap, r.cap+3, 14)):
        tables = [
            reference_errors(r, n, t) if r.admissible(n) else {}
            for n, t in ((m,r.t), (m+1,r.t-1), (m-1,r.t-1))
        ]
        x = tuple(rng.randrange(32) for _ in range(m))
        for i in range(12):
            offset = rng.getrandbits(r.base.long)
            if i % 4:
                j = rng.randrange(m)
                guess = (x, x[:j]+(7,)+x[j:], x[:j]+x[j+1:])[i % 3]
                offset = r.base.observation(guess) ^ (131071 << r.base.header)
                if i % 2 and r.t == 2:
                    offset ^= r.base.column((j+2) % len(guess), 13)
            assert r._scan(x, r.hypotheses(m), offset) == reference(r, x, tables, offset)
        del tables


def solve(r, n, value, bits):
    raw, width = r.base.center(value, bits)
    basis = BinaryBasis()
    for i, b in product(range(n), range(5)):
        basis.add(r.base.column(i, 1 << b) % (1 << width), i*5+b)
    rest, mask = basis.reduce(raw)
    assert not rest
    seq = [0]*n
    for bit in _indices(mask):
        seq[bit//5] |= 1 << (bit%5)
    return tuple(seq)


@pytest.mark.parametrize("protection", ["one", "two"])
@pytest.mark.parametrize("family", ["grouped", "wider", "known"])
@pytest.mark.parametrize("alpha", [.01, .001])
def test_one_complete_edit(protection, family, alpha):
    r = Sync(KEY, protection=protection, family=family, alpha=alpha)
    assert 0 < r.false_alarm <= alpha
    rng = Random(541173)
    for n in ((21,) if r.known else (r.cap-1, r.cap, r.cap+1, 2*r.cap)):
        assert r.admissible(n)
        for bits, value in ((0,None), (8,0), (8,255), (16,0), (16,65535)):
            seq = solve(r, n, value, bits)
            assert sum(1 for _ in perturbations(seq)) == 1+32*n+32*(n+1)
            for x in perturbations(seq):
                if r.t == 2 and x != seq:
                    j = rng.randrange(len(x))
                    x = x[:j]+(x[j]^5,)+x[j+1:]
                h = r.read(x)
                assert h.reason == 'ambiguous' or (
                    h.detected and h.value == value and h.bits == bits and h.p <= alpha
                )


def test_symbol_rows_and_boundaries():
    r = Sync(KEY)
    assert r.base.symbols("Два? !… Три 3.14 слова. Ещё фраза!") == tuple(
        r.base.symbol(x) for x in ("Два", "Три слова", "Ещё фраза")
    )
    assert r.decode("Ещё одна фраза.").reason == "short"
    assert r.decode("Длинная фраза без точки " * 20).reason == "rank_or_length"
    assert all(not r.admissible(m) for m in range(9))
    with pytest.raises(ValueError):
        r.read([32]*21)
    assert r.encode([["Пара слов."]]*21, 111, bits=8) is None


@pytest.mark.parametrize("cap,t,cost", [(17,1,1040),(20,2,523672),(32,1,1985),(32,2,1402162)])
def test_cost(cap, t, cost):
    assert max(budget(m, cap, t) for m in range(1, 100)) == cost


def test_small_union_sets():
    r = Sync(KEY)
    for m in (1, 2, 4, 17, 26):
        seq = tuple((13*i+7) % 32 for i in range(m))
        corrections = {r.base.observation(x) for x in perturbations(seq)}
        assert len(corrections) <= budget(m, r.cap, 1)
    r = Sync(KEY, protection="two")
    for m in (2, 3, 4):
        seq = tuple((13*i+7) % 32 for i in range(m))
        corrections = set()
        for x in perturbations(seq):
            y = r.base.observation(x)
            corrections.add(y)
            for i in range(len(x)):
                corrections.update(y ^ r.base.column(i, a) for a in range(32))
        assert len(corrections) <= budget(m, r.cap, 2)


def test_certificate():
    r = Sync(KEY)
    rng = Random(541172)
    # Artificial words to exercise all phases without reading a source corpus.
    def token():
        return ''.join(rng.choices('abcdefghijklmnopqrstuvwxyz', k=8))

    rows = [[Pair(token(), token()) for _ in range(4)]+['.'] for _ in range(21)]
    certified = r.certify(rows, 9216, bits=16)
    assert certified.written is not None
    assert certified.observations >= 1377
    seq = r.base.symbols(certified.written.text)
    for x in perturbations(seq):
        h = r.read(x)
        assert h.detected and h.bits == 16 and h.value == 9216
    for j in range(21):
        raw = certified.written.text.split('.')
        del raw[j]
        assert r.decode('.'.join(raw)).value == 9216
    with pytest.raises(ValueError):
        Sync(KEY, protection="two").certify(rows, 9216, bits=16)
@pytest.mark.parametrize("bits,value", [(0,None),(8,0),(16,0),(16,2026)])
def test_cli_roundtrip(capsys, monkeypatch, bits, value):
    import io
    import json
    from .cli import main
    args = ["encode", "--report"]
    if bits:
        args += ["--value", str(value), "--bits", str(bits)]
    main(args)
    raw = capsys.readouterr()
    assert json.loads(raw.err)["covered_per_message"] == 1377
    # Remove the first sentence. Ordinary reader has no known original n.
    received = raw.out.split(".",1)[1]
    monkeypatch.setattr("sys.stdin",io.StringIO(received))
    main(["decode"])
    response = json.loads(capsys.readouterr().out)
    assert response["detected"]
    assert response["bits"] == bits
    assert response["value"] == value
    assert response["binary"] == (f"{value:0{bits}b}" if bits else None)
