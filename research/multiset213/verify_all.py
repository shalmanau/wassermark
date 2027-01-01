"""Cross-check every recorded coverage by two lists, without the packed DP."""

from collections import Counter
import json
from hashlib import sha256
from pathlib import Path

from research.holdout198.cache import documents, fetch
from research.holdout198.study import EVAL_HASH, messages
from wassermark.meaning_native import prepare, safe_bank

from .codec import S205, P10
from .exact import count, quotient, split


def verify(root):
    source = root / "test.jsonl"
    assert sha256(source.read_bytes()).hexdigest() == EVAL_HASH
    path = Path(__file__).with_name("results") / "all-messages.json"
    records = {
        row["index"]: row
        for group in json.loads(path.read_text()).values()
        for row in group["articles"]
    }
    methods = Counter()
    for i, did, _, text in documents(source, 0, 160, [1000]):
        raw, _ = fetch(root / "cache" / "1000" / (did + ".json"), text)
        bank = safe_bank(text, prepare(text, raw))
        msg = int(messages(i, did, [None] * 160)["raw0"][-4:], 16)
        for p in (S205, P10):
            expected = records[i][p.name]
            if not bank:
                assert not expected["messages"] and not expected["reachable"]
                methods["empty"] += 1
                continue
            origin, groups = p.geometry(text, bank)

            def project(x):
                z = p.project(x, 1)
                return ((z & 0x1FFFF) << 16) | ((z >> 17) & 0xFFFF)

            rows = [[project(op.step) for op in row] for row in groups]
            trimmed = False
            while split(quotient(rows)[1])[-1] > 250000:
                # A subset can certify a full cover, never a partial one.
                max(rows, key=len).pop()
                trimmed = True
            got = count(project(origin), rows, msg)
            assert not trimmed or got["messages"] == 65536, "inconclusive subset"
            assert got["messages"] == expected["messages"]
            assert got["reachable"] == expected["reachable"]
            methods["subset_full" if trimmed else "join"] += 1
    assert methods.total() == 320
    print(dict(methods))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(**vars(parser.parse_args()))
