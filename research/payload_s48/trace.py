"""Integrate over the conditional tape without replacing a single generated token."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from research.payload_boundary.reader import layout
from research.trace_s49.steps import steps
from wassermark.prose_generate import vocabulary
from .code import LAW, W, heads, symbols
from .race import Chance, Projection

NAMES = ("H", "G", "C", "T", "ideal")
SIZES = (70, 100, 150, 200)
WIDTHS = (8, 16)
LEVELS = (.01, .001)
REPEATS = 128


@dataclass
class Tape:
    elapsed: np.ndarray
    rate: np.ndarray
    event: np.ndarray
    lost: np.ndarray

    @classmethod
    def empty(cls, n):
        return cls(np.zeros(n), np.zeros(n), np.ones(n), np.ones(n, dtype=bool))

    def observe(self, i, elapsed, rate, total, winner):
        self.elapsed[i], self.rate[i], self.event[i], self.lost[i] = elapsed, rate, total, not winner

    def times(self, v, residual):
        return self.elapsed-self.rate*np.log1p(-v*self.event)+self.lost*residual


class Posterior:
    """Independent hidden exponentials given a plain path with known logits."""

    def __init__(self, tok, text):
        self.ids = heads(tok, text)
        self.n = len(self.ids)
        h = layout(tok, text)
        self.local = {a: (i+1, j) for i, (a, j) in enumerate(
            pair for pair, start in zip(h.events, h.head, strict=True) if start)}
        assert [x for i,x in self.local.values()] == self.ids[1:]
        self.tapes = {k: Tape.empty(self.n) for k in NAMES}
        self.closed = set()
        self.spent = set()
        self.ticks = {"C": defaultdict(float), "T": defaultdict(float)}
        self.info = Counter()

    def legacy(self, addr, codes, p, selected):
        if addr in self.spent or codes[selected] is None or addr not in self.local:
            return
        race = Chance.make(codes, p)
        if race is None or len(race.heads) < 2:
            return
        self.spent.add(addr)
        i, x = self.local[addr]
        self.tapes["H"].observe(i, 0., race.mass.get(x, 0.), 1., codes[selected]==x)

    def visit(self, views, p, selected):
        pos, codes, addr, full = views
        self.legacy(addr, full, p, selected)
        if pos in self.closed:
            return
        base = Chance.make(codes, p)
        if base is None:
            return
        tilted = Chance.make(codes, p, tilted=True)
        self.info["offered"] += 1
        self.info["expected_kl"] += base.total*tilted.price
        self.info["max_kl"] = max(self.info["max_kl"], tilted.price)
        self.info["max_ratio"] = max(self.info["max_ratio"],
                                     max(tilted.mass[h]/base.mass[h] for h in base.heads))
        self.info["entropy_nats"] += base.total*math.fsum(-x*math.log(x) for x in base.mass.values())
        w = codes[selected]
        if w is None:
            self.info["skips"] += 1
            if pos < self.n:
                for k, race in (("C", base), ("T", tilted)):
                    for h, z in race.mass.items():
                        self.ticks[k][pos, h] += race.cutoff*z
                    # A skipped step may itself advance the lexical stream, or
                    # the winning word can be revealed without its whole prefix.
                    x = self.ids[pos]
                    self.tapes[k].elapsed[pos] = self.ticks[k][pos, x]
                self.tapes["ideal"].elapsed[pos] = self.ticks["C"][pos, x]
            return
        self.closed.add(pos)
        self.info["log_ratio"] += math.log(tilted.mass[w]/base.mass[w])
        if pos >= self.n:
            return
        self.info["wins"] += 1
        x = self.ids[pos]
        self.info["aligned"] += int(x == w)
        self.info["shifted"] += int(self.ticks["C"][pos,x] > 0)
        self.tapes["G"].observe(pos, 0., base.mass.get(x, 0.), 1., x==w)
        for k,race in (("C", base), ("T", tilted)):
            self.tapes[k].observe(pos, self.ticks[k][pos, x], race.mass.get(x, 0.), race.total, x==w)
        self.tapes["ideal"].observe(pos, self.ticks["C"][pos, w], base.mass[w], base.total, True)


def project_trace(data, item, projection):
    tok = projection.tok
    if tok.decode(item["ids"], skip_special_tokens=False).strip().rstrip("\ufffd") != item["text"]:
        raise ValueError("incompatible raw and canonical tokenizers")
    posterior = Posterior(tok, item["text"])
    for s in steps(data, item):
        if s.ready:
            posterior.visit(projection(s.prefix, s.options), s.prob, s.selected)
        else:
            posterior.info["offline"] += 1
    return posterior


def evaluate(tape, rng, *, repeats=REPEATS):
    n = tape.n
    v = rng.random((repeats, n))
    residual = rng.exponential(size=(repeats, n))
    times = {k: row.times(v, residual) for k, row in tape.tapes.items()}
    out = {}
    for leg in ("full", *(str(s) for s in SIZES if s <= n)):
        take = n if leg=="full" else int(leg)
        stats = {}
        for label, e in times.items():
            w = W[symbols(e[:, int(label=="H"):take])]
            units = w.shape[1]
            total, high = w.sum(axis=1), w.max(axis=1, initial=0)
            stats[label] = dict(mean=float(w.mean()) if units else None)
            for alpha in LEVELS:
                for b in WIDTHS:
                    key = f"{b}_{alpha}"
                    if label=="H":
                        stats[label][key] = dict(clean_high=float(
                            np.mean(total >= LAW.cutoff(units, b, alpha))) if take >= 8 else 0.)
                    else:
                        p = LAW.threshold_bounds(units, b, alpha, total, high)
                        stats[label][key] = {k:float(np.mean(x)) for k, x in p.items()}
        out[leg] = stats
    return out


def groups(records):
    answer = []
    for condition in sorted(set(r["group"] for r in records)):
        rows = [r for r in records if r["group"]==condition]
        for leg in ("all", "range", *(str(s) for s in SIZES)):
            selected = [r for r in rows if leg=="all" or (70<=r["words"]<=200 if leg=="range"
                                                          else r["words"]>=int(leg))]
            if not selected:
                continue
            idx = leg if leg.isdecimal() else "full"
            logwt = np.array([r["info"].get("log_ratio",0.) for r in selected])
            wt = np.exp(logwt-logwt.max())
            weights = wt/wt.sum()
            one = dict(group=condition, leg=leg, n=len(selected), ess=float(1./(weights@weights)),
                       weights_sum=float(np.exp(logwt).sum()), weights_max=float(weights.max()))
            for label in (*NAMES, "T_weighted"):
                origin = label.split("_")[0]
                z = [r["results"][idx][origin] for r in selected]
                aggregate = {}
                for alpha in LEVELS:
                    for b in WIDTHS:
                        k = f"{b}_{alpha}"
                        aggregate[k] = {stat:float(np.average(
                            [r[k][stat] for r in z], weights=weights if label=="T_weighted" else None))
                            for stat in z[0][k]}
                one[label] = aggregate
            answer.append(one)
    return answer


def series(root):
    """S49-C or AR4, paired 7B, or the separately audited local S49-D."""
    if (root/"answers.jsonl").exists():
        paths = ["answers.jsonl"]
    elif (root/"ar.jsonl").exists():
        paths = ["ar.jsonl","fast.jsonl"]
    else:
        paths = ["fast.jsonl"]
        manifest = Path(__file__).parents[1]/"trace_s49"/"audit_fastcpu.json"
        files = json.loads(manifest.read_bytes())["files"]
        if sum(k.endswith(".npz") for k in files)!=12 or any(hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest
                                 for name,digest in files.items()):
            raise ValueError("not the audited S49-D inputs")
    items = [json.loads(row) for f in paths for row in (root/f).read_text().splitlines()]
    if paths==["fast.jsonl"] and (len(items)!=12 or {r["file"] for r in items}!={k for k in files if k.endswith(".npz")}):
        raise ValueError("incomplete S49-D archive")
    return items


def jobs(root, tok, *, repeats=REPEATS):
    labels = series(root)
    projection = Projection(tok)
    result = []
    for i, item in enumerate(sorted(labels, key=lambda x:(x["model"],x["id"]))):
        stem = root/item["file"]
        lang, q, style = item["id"].split("-")
        case = ("ar4","ar","fast").index(item["model"])
        print(i, item["file"], file=sys.stderr, flush=True)
        with np.load(stem, allow_pickle=False) as data:
            state = project_trace(data, item, projection)
        info = dict(state.info)
        info["aligned_H"] = int((~state.tapes["H"].lost).sum())
        result.append(dict(group="-".join((item["model"], lang, style)), q=int(q), info=info,
                           words=state.n, capped=item["capped"], file=item["file"],
                           sha=hashlib.sha256(stem.read_bytes()).hexdigest(),
                           results=evaluate(state, np.random.default_rng([484801, case, i]),
                                            repeats=repeats)))
    return dict(repeats=repeats, rows=result, summary=groups(result))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("tok")
    arg.add_argument("root", type=Path)
    arg.add_argument("out", type=Path)
    opt = arg.parse_args()
    result = jobs(opt.root, vocabulary(opt.tok))
    opt.out.write_text(json.dumps(result, allow_nan=False, separators=(",",":"))+"\n")
    for x in result["summary"]:
        if x["leg"] not in ("range","all"):
            continue
        print(x["group"], x["leg"], x["n"], round(x["ess"], 2), flush=True)
        for b in (8, 16):
            print(b, {k:round(x[k][f"{b}_0.01"]["clean_high" if k=="H" else "robust_low"], 3)
                      for k in (*NAMES, "T_weighted")}, flush=True)
