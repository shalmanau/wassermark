"""Cross-check quotient enumeration by brute force on small grouped banks."""

from random import Random

from .exact import count


def test_dynamic_binary_groups_and_complements():
    groups = [[0, 7], [0, 7, 9], [0, 7, 9, 14, 12], [0, 1 << 16]]
    # The second and third groups become binary as earlier rows are absorbed.
    result = count(1 << 16, groups, 12)
    assert result["messages"] == 8
    assert result["left"] == result["right"] == 1
    assert result["reachable"]
    assert count(1 << 22, groups, 12)["messages"] == 0


def test_every_16_bit_payload_free():
    groups = [[0, 1 << k] for k in range(16)]
    result = count(0x5AEF, groups, 0xFFFF)
    assert result["messages"] == 65536 and result["reachable"]


def test_independent_brute_force():
    rng = Random(213)
    for it in range(100):
        bits = 16 + it % 8
        origin = rng.getrandbits(bits)
        groups = [
            [0] + [rng.getrandbits(bits) for _ in range(rng.randint(1, 4))]
            for _ in range(rng.randrange(8))
        ]
        values = {origin}
        for row in groups:
            values = {v ^ step for v in values for step in row}
        possible = {v for v in values if v < 65536}
        for msg in (rng.getrandbits(16), min(possible, default=0)):
            outcome = count(origin, groups, msg)
            assert outcome["messages"] == len(possible)
            assert outcome["reachable"] == (msg in possible)
