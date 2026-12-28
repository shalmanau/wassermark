"""Replay all stored S12 cases before interpreting S12r. Do not overwrite S12."""
from collections import Counter
from hashlib import sha256
import json

from .common import FOLDER, key, reader, source


def main():
    counts = Counter()
    for line in (FOLDER/"cases.jsonl").read_text().splitlines():
        item = json.loads(line)
        profile,alpha = item["profile"].split("-")
        r = reader(profile,key(item["seed"]),float(alpha))
        p = r.prepare(source(item["material"])[0])
        for series in ("primary","random_32","random_64"):
            for x in item[series]:
                value = bytes.fromhex(x["data"]) or None
                out = p.encode(value)
                if out:
                    assert x["status"]=="ok"
                    assert x["sha256"] == sha256(out.text.encode()).hexdigest()
                    assert x["attempts"]==out.attempts and x["changed"]==len(out.changed)
                elif p.solve(value) is None:
                    assert x["status"] in ("rank","unreachable")
                else:
                    assert x["status"]=="uncertified"
                counts[x["status"]] += 1
    print(counts)


if __name__ == "__main__":
    main()
