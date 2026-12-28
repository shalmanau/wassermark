"""B7 frozen presence-only LocalRace responses and exhaustive edit-position checks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import gammaincc

from research.pivot_choice.features import tokenizer
from wassermark.joint import EDITOR
from wassermark.local_certificate import LocalCertificate, RULES, SCALE
from wassermark.local_race import LocalRace
from wassermark.wordcode import words


def sources(absolute, fast):
    rows = [r for line in absolute.read_text().splitlines() if
            (r := json.loads(line))["scheme"] == "local" and r["edit"] == "clean"
            and r["group"] in {f"ar4local-{i:02}" for i in range(4, 8)}]
    if len(rows) != 4 or any(r["bit"] is not None or r["key"] != 2039 for r in rows):
        raise ValueError("unexpected LocalRace presence panel")
    for row in rows:
        yield row["group"], row["text"], 2039
    for i in (1, 3):
        data = json.loads((fast/f"{i:02}-presence.json").read_text())
        yield f"fast-{i:02}", data["text"], 2028


def explicit(text, cert, b, summary):
    tok = cert.race.tok
    raw = words(text)
    probes = sorted({"й", "я", "вода", "например", "the", "perhaps", "water", "nearby",
                     raw[0], raw[len(raw)//2], raw[-1]})
    total = 0
    worst = {"delete": 0., "sub": np.zeros(6), "ins": np.zeros(6)}
    for i in range(len(raw)+1):
        for kind in ("ins", "sub", "delete"):
            if i == len(raw) and kind != "ins":
                continue
            for w in probes if kind != "delete" else ("",):
                k = len(tok.encode((" " if i else "")+w, add_special_tokens=False).ids) if w else 0
                if k > 6:
                    continue
                new = raw[:i]+words(w)+raw[i+int(kind != "ins"):]
                obs = cert.race.detect(" ".join(new))
                p = float(gammaincc(obs["units"], obs["s1"]))
                if kind == "delete":
                    worst[kind] = max(p, worst[kind])
                    bound = b.deleted[i]
                    if p > summary["delete"]+1e-12 or obs["units"] != b.delete_n[i]:
                        raise ArithmeticError("incorrect deletion certificate")
                else:
                    worst[kind][k-1:] = np.maximum(worst[kind][k-1:], p)
                    table = b.substituted if kind == "sub" else b.inserted
                    bound = int(table[:, i, k-1].max())
                    if p > summary["syntax"][kind][k-1]+1e-12:
                        raise ArithmeticError("incorrect edit certificate")
                if bound/SCALE > obs["s1"]+1e-12:
                    raise ArithmeticError("score exceeded true observation")
                total += 1
    return dict(n=total, delete=worst["delete"], sub=worst["sub"].tolist(), ins=worst["ins"].tolist())


def statistics(rows, alpha):
    out = dict(clean=sum(r["bounds"]["clean"] <= alpha for r in rows),
               delete=sum(r["bounds"]["delete"] <= alpha for r in rows))
    for rule in RULES:
        def curve(kind):
            return np.array([r["bounds"][rule][kind] for r in rows]) <= alpha
        deletion = np.array([r["bounds"]["delete"] for r in rows])[:, None] <= alpha
        sub, ins = curve("sub"), curve("ins")
        out[rule] = dict(sub=sub.sum(axis=0).tolist(), ins=ins.sum(axis=0).tolist(),
                         sub_del=(sub & deletion).sum(axis=0).tolist(),
                         all=(sub & ins & deletion).sum(axis=0).tolist())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("local", "fast", "tokenizer", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    tok = tokenizer(args.tokenizer)
    seen = {}
    rows = []
    for group, text, key in sources(args.local, args.fast):
        if key not in seen:
            seen[key] = LocalCertificate(LocalRace(tok, np.random.default_rng([8, key]).bytes(32)))
        cert = seen[key]
        t = process_time()
        b = cert.bounds(text)
        summary = b.summary()
        ms = 1000*(process_time()-t)
        d = cert.race.detect(text)
        rows.append(dict(group=group, sha256=hashlib.sha256(text.encode()).hexdigest(),
                         units=d["units"], words=d["count"], ms=ms,
                         unedited=float(gammaincc(d["units"], d["s1"])), bounds=summary,
                         probes=explicit(text, cert, b, summary)))
        print(group, ms, rows[-1]["unedited"], summary["syntax"]["sub"], flush=True)
    levels = (.01, .001, (1-EDITOR)*.01/4)
    table = {str(a): {name: statistics(data, a) for name, data in
                     (("ar", rows[:4]), ("fast", rows[4:]), ("total", rows))} for a in levels}
    out = dict(rows=rows, levels=levels, table=table, primary_pass=table["0.01"]["total"]["syntax"]["sub_del"][2] >= 2,
               secondary_pass=table[str(levels[-1])]["total"]["syntax"]["sub_del"][2] >= 1)
    args.out.write_text(json.dumps(out, allow_nan=False, indent=1)+"\n")
    print("gate", out["primary_pass"], out["secondary_pass"])


if __name__ == "__main__":
    main()
