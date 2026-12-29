"""S48p diagnostics. Only published text or a checked unmarked trajectory is used."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from research.trace_s49.steps import END, steps
from wassermark.prose_generate import vocabulary

from .code import heads
from .prefix import PROFILES, Reveal, frontier, select_position
from .race import Projection
from .trace import (LEVELS, WIDTHS, REPEATS, SIZES, Posterior, evaluate)


class LetterPosterior(Posterior):
    def __init__(self, tok, text, rule):
        super().__init__(tok, text)
        self.ids = frontier(text, rule, terminal=True)
        assert len(self.ids)==self.n
        self.rule = rule

    def legacy(self, addr, codes, p, selected):
        # The H control is reported only by trace.py at its own addresses.
        return None

    def consume(self, rows, s):
        view = select_position(rows, s.prob, self.closed)
        if view is not None:
            self.visit(view, s.prob, s.selected)
            if (self.rule != "P2-early" and
                    self.info["wins"] != self.info["aligned"]):
                raise ValueError("claimed a stable letter before it was final")


def compare_alignment(tok, path):
    decode = Reveal(tok)
    project = Projection(tok)
    result = []
    summary = Counter()
    for item in json.loads(path.read_bytes())["answers"]:
        raw = item["text"]
        seq = tok.encode(raw,add_special_tokens=False).ids
        text = tok.decode(seq,skip_special_tokens=False)
        if text != raw:
            raise ValueError("mismatch on roundtrip")
        target = {k:frontier(text,k,terminal=True) for k in PROFILES}
        target["BPE"] = heads(tok,text)
        n = len(target["BPE"])
        observed = {k:{} for k in target}
        for i,col in enumerate([*seq,END]):
            prefix = seq[:i]
            pos,codes,_,_ = project(prefix, [col])
            if codes[0] is not None:
                observed["BPE"].setdefault(pos,codes[0])
            jobs = decode.candidates(prefix,[col])
            for rule, rows in jobs.items():
                # With the single observed continuation the entropy scores
                # all tie at zero, so the first eligible position wins.
                if rows:
                    j = min(rows)
                    observed[rule].setdefault(j,rows[j][0])
        rec = Counter(words=n)
        for k, wanted in target.items():
            rec[k+"_read"] = sum(i in observed[k] for i in range(n))
            rec[k+"_hit"] = sum(observed[k].get(i)==t for i,t in enumerate(wanted))
            if k not in ("P2-early","BPE"):
                assert rec[k+"_read"]==rec[k+"_hit"]
        result.append(dict(source=item["source"],bits=item["bits"],**rec))
        summary.update(rec)
    return dict(summary=summary, rows=result, sha=hashlib.sha256(path.read_bytes()).hexdigest())


def project_trace(data, item, reveal):
    tok = reveal.tok
    raw = tok.decode(item["ids"],skip_special_tokens=False).strip().rstrip("\ufffd")
    if raw != item["text"]:
        raise ValueError("incompatible raw and canonical tokenizers")
    states = {k:LetterPosterior(tok,raw,k) for k in PROFILES}
    for s in steps(data, item, include_tail=True):
        if not s.ready:
            continue
        jobs = reveal.candidates(s.prefix,s.options)
        for k,state in states.items():
            state.consume(jobs[k],s)
    return states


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
            one = dict(group=condition,leg=leg,n=len(selected))
            for rule in PROFILES:
                choices = {}
                for mode in ("G","C"):
                    z = [r["results"][rule][idx][mode] for r in selected]
                    aggregate = {}
                    for a in LEVELS:
                        for b in WIDTHS:
                            k = f"{b}_{a}"
                            aggregate[k] = {stat:float(np.mean([r[k][stat] for r in z]))
                                            for stat in z[0][k]}
                    choices[mode] = aggregate
                one[rule] = choices
            answer.append(one)
    return answer


def jobs(root, tok, *, repeats=REPEATS):
    data = ["answers.jsonl"] if (root/"answers.jsonl").exists() else ["ar.jsonl", "fast.jsonl"]
    labels = [json.loads(row) for f in data for row in (root/f).read_text().splitlines()]
    reveal = Reveal(tok)
    result = []
    for i, item in enumerate(sorted(labels, key=lambda x:(x["model"],x["id"]))):
        stem = root/item["file"]
        lang, q, style = item["id"].split("-")
        case = ("ar4","ar","fast").index(item["model"])
        print(i, item["file"], file=sys.stderr, flush=True)
        with np.load(stem, allow_pickle=False) as data:
            states = project_trace(data, item, reveal)
        scores, info = {}, {}
        for rule,state in states.items():
            metrics = evaluate(state,np.random.default_rng([484801,case,i]),repeats=repeats)
            scores[rule] = {l:{k:r[k] for k in ("G","C")} for l,r in metrics.items()}
            info[rule] = {k:int(state.info[k]) for k in ("offered","skips","wins","aligned","shifted")}
            info[rule]["entropy_nats"] = state.info["entropy_nats"]
        result.append(dict(group="-".join((item["model"], lang, style)), q=int(q), info=info,
                           words=states["P2"].n, capped=item["capped"], file=item["file"],
                           sha=hashlib.sha256(stem.read_bytes()).hexdigest(),results=scores))
    summary = groups(result)
    # The full response is retained per row. Prefixes use the aggregate tables.
    for r in result:
        for rule in PROFILES:
            r["results"][rule] = r["results"][rule]["full"]
    return dict(repeats=repeats, rows=result, summary=summary)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("tok")
    arg.add_argument("root")
    arg.add_argument("out", type=Path)
    opt = arg.parse_args()
    tok = vocabulary(opt.tok)
    if opt.root=="archive":
        src = Path(__file__).parents[1]/"payload_boundary"/"gpu_answers.json"
        result = compare_alignment(tok,src)
        print(result["summary"])
    else:
        result = jobs(Path(opt.root),tok)
        for x in result["summary"]:
            if x["leg"] not in ("range","all"):
                continue
            print(x["group"], x["leg"], x["n"], flush=True)
            for b in (8, 16):
                print(b, {k:round(x[k]["C"][f"{b}_0.01"]["robust_low"], 3)
                          for k in PROFILES},flush=True)
    opt.out.write_text(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n")
