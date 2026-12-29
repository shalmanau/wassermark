"""Measure S16-E information remaining in the aggregate quantities only."""
from __future__ import annotations

from collections import Counter
import json
from math import gcd
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from research.rewriter4.tasks import PROMPTS, cases
from wassermark.paired_examples import DOMAINS, N, P, facts_from

HERE = Path(__file__).parent


def count(path, data, pairs):
    d = gcd(*(a for a, _ in data))
    v = gcd(*(b for _, b in data))
    body = f"{len(data)} {pairs}\n" + "".join(f"{a//d} {b//v}\n" for a, b in data)
    raw = subprocess.check_output([path], input=body, text=True)
    stats = {"total": Counter(), "both": Counter()}
    for line in raw.splitlines():
        name, mult, freq = line.split()
        stats[name][int(mult)] += int(freq)
    for hist in stats.values():
        if sum(mult*n for mult,n in hist.items()) != pairs:
            raise AssertionError("incorrect number of pairs")
    return stats


def validate(path):
    data = [(j, i*j) for i in range(1, 5) for j in range(1, 6)]
    for p in (1, 17, 179, 190):
        ords = [(i,j) for j in range(len(data)) for i in range(j)][:p]
        pairs = [(data[i][0]+data[j][0], data[i][1]+data[j][1]) for i,j in ords]
        got = count(path, data, p)
        assert Counter(Counter(pairs).values()) == got["both"]
        assert Counter(Counter(b for _, b in pairs).values()) == got["total"]


def support(hist):
    result = {"size": sum(hist.values()), "max_frequency": max(hist)}
    for bits in (8, 16):
        for alpha in (.001,.01):
            m = 1 << bits
            result[f"{bits}/{alpha}"] = {
                "cap": min(1., result["size"]*alpha/m),
                "uniform_cap": min(1., sum(n*min(alpha/m, mult/P) for mult, n in hist.items())),
            }
    return result


def short(rows):
    results = Counter()
    by_id = {r["id"]: r["text"] for r in rows}
    idx = list(PROMPTS).index("short")
    for i, job in enumerate(cases()):
        domain = DOMAINS[job["domain"]]
        text = by_id[i * len(PROMPTS) + idx]
        obs = Counter(facts_from(text))
        a, b = [domain.quantities(j) for j in job["pair"]]
        total = (a[2][0], a[2][1]+b[2][1])
        elapsed = (a[1][0], a[1][1]+b[1][1])
        if obs == Counter([total]):
            tag = "total"
        elif obs == Counter([total, elapsed]):
            tag = "both"
        else:
            tag = "other"
        results[tag] += 1
        results[f"{domain.name}/{tag}"] += 1
        results[f"{job['bits']}/{tag}"] += 1
    return dict(results)


def run(rows):
    output = {"short": short(rows)}
    with TemporaryDirectory() as work:
        program = str(Path(work) / "aggregate")
        subprocess.run(["g++", "-std=c++17", "-O3", str(HERE / "aggregate.cpp"), "-o", program],
                       check=True)
        validate(program)
        for domain in DOMAINS:
            points = [domain.values(j)[1:] for j in range(N)]
            hist = count(program, points, P)
            hist["either"] = hist["total"] + hist["both"]
            output[domain.name] = {k:support(h) for k,h in hist.items()}
    return output


if __name__ == "__main__":
    path = HERE.parent / "rewriter4" / "outputs.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = run(rows)
    (HERE/"totals.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result["short"])
    for family in DOMAINS:
        print(family.name, [(d, v["size"], v["16/0.001"]) for d, v in result[family.name].items()])
