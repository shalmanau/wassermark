"""S152. Serial local HTTP timings, without a model process in the benchmark."""

import argparse
from collections import Counter
from hashlib import sha256
from http.client import HTTPConnection, IncompleteRead
import json
from math import ceil
from pathlib import Path
from random import Random
import re
from statistics import median
from time import perf_counter_ns

HERE = Path(__file__).parent
PORTS = {"reveal": 3000, "hide": 3033}
HEADERS = {"Content-Type": "application/json", "X-Wassermark": "1", "Connection": "close"}


def checked(folder, name, expected):
    value = (folder / name).read_bytes()
    if sha256(value).hexdigest() != expected:
        raise ValueError(f"input file differs from published digest: {name}")
    return value.decode("utf-8")


def entry(folder, name):
    sums = (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    table = {row[66:]: row[:64] for row in sums}
    return checked(folder, name, table[name])


def cases(reviewed, examples):
    data = json.loads(entry(reviewed, "checks.json"))
    assert data["series"] == "S149" and len(data["articles"]) == 18
    reads, writes = [], []
    for doc in data["articles"]:
        group = str(doc["paragraphs"])
        folder = doc["folder"]
        source = checked(reviewed, folder + "/source.txt", doc["sha256"])
        edits = entry(reviewed, folder + "/edits.json")
        for t in doc["trials"]:
            ident = len(writes) + 1
            msg = t["message"]
            writes.append((ident, group, msg, t.get("raw_sha256"),
                           dict(text=source, proposals=edits, message=msg, hex64=len(msg) == 16)))
            if t["ok"]:
                text = checked(reviewed, folder + "/" + t["file"], t["sha256"])
                reads.append((ident, group, msg, None, dict(text=text)))
    text = entry(examples, "05-local/number.txt")
    reads.append((43, "large", "036cf7c6aea61b1f", None, dict(text=text)))
    assert len(reads) == 40 and len(writes) == 42
    return reads, writes


def request(action, data):
    if action == "reveal" and set(data) != {"text"}:
        raise ValueError("the reader may only see the final text")
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    for retry in range(3):
        conn = HTTPConnection("127.0.0.1", PORTS[action], timeout=120)
        try:
            start = perf_counter_ns()
            conn.request("POST", "/api/" + action, body, HEADERS)
            response = conn.getresponse()
            raw = response.read()
            elapsed = perf_counter_ns() - start
        except (ConnectionError, IncompleteRead):
            if action != "reveal" or retry == 2:
                raise
            continue
        finally:
            conn.close()
        if response.status != 200:
            raise RuntimeError(f"{action} failed with status {response.status}")
        return elapsed, json.loads(raw), retry


def outcome(result, msg):
    if result.get("ok"):
        return "exact" if result.get("message") == msg else "wrong"
    if result.get("possible"):
        return "tentative"
    return "ambiguous" if result.get("ambiguous") else "refused"


def stats(rows):
    elapsed = sorted(r["us"] for r in rows)
    n = len(rows)
    return dict(n=n, results=dict(Counter(r["result"] for r in rows)),
                median_ms=round(median(elapsed) / 1000, 4),
                p95_ms=elapsed[ceil(0.95 * n) - 1] / 1000,
                max_ms=elapsed[-1] / 1000)


def run(action, inputs):
    seed = 152 if action == "reveal" else 1521
    rng = Random(seed)
    rows = []
    for cycle in range(1, 4):
        order = list(inputs)
        rng.shuffle(order)
        for ident, group, message, expected, data in order:
            ns, result, retries = request(action, data)
            row = dict(cycle=cycle, id=ident, group=group, us=round(ns / 1000))
            if action == "reveal":
                row["result"] = outcome(result, message)
            elif result.get("ok"):
                output = result["text"]
                row["matches"] = sha256(output.encode()).hexdigest() == expected
                _, answer, more = request("reveal", {"text": output})
                retries += more
                row["result"] = outcome(answer, message)
            else:
                row.update(result="refused", matches=expected is None)
            if retries:
                row["retries"] = retries
            rows.append(row)
        print(action, cycle, stats(rows[-len(order):]), flush=True)
    by_group = {k: stats([r for r in rows if r["group"] == k])
                for k in sorted({r["group"] for r in rows})}
    result = dict(action=action, seed=seed, cycles=3, groups=by_group,
                  retries=sum(r.get("retries", 0) for r in rows))
    if action == "hide":
        result["matches_s146"] = sum(r["matches"] for r in rows)
        result["exact_only"] = stats([r for r in rows if r["result"] == "exact"])
    else:
        text = inputs[-1][-1]["text"]
        result["large_chars"] = len(text)
        result["large_words"] = len(re.findall(r"[^\W_]+", text))
    print(result, flush=True)
    result["observations"] = rows
    (HERE / (action + ".json")).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed", type=Path)
    parser.add_argument("examples", type=Path)
    parser.add_argument("--only", choices=PORTS)
    args = parser.parse_args()
    reads, writes = cases(args.reviewed, args.examples)
    if args.only != "hide":
        run("reveal", reads)
    if args.only != "reveal":
        run("hide", writes)
