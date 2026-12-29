"""S46-T. Replay conditional clock vectors on a verified S49 trajectory, CPU only."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import gammaincc, ndtr, ndtri_exp

from wassermark.projector import QwenProjector
from wassermark.word_track_race import TrackRace
from wassermark.wordcode import MIN_WORDS
from .archive import prior
from .reader import ALPHAS, METHODS, evaluate, layout
from .train import tokenizer

PAD, START, END = 151643, 151644, 151645
REPEATS = 256
EXTRAS = ("known_exp", "known_normal", "known_full")
TEMP = .75
EPSILON = 1/(1+9**(1/TEMP))
UPPER = -(1-EPSILON)*math.log2(1-EPSILON)-EPSILON*math.log2(EPSILON/63)


@dataclass
class Step:
    slot: int
    allowed: bool
    prob: np.ndarray
    chosen: int  # index into ids, not token ID
    ids: list
    forward: int
    confidence: float

    @property
    def token(self):
        return self.ids[self.chosen]


@dataclass
class Race:
    slot: int
    target: int
    probs: dict


def entropy(p):
    positive = p[p > 0]
    return -float(np.dot(positive,np.log2(positive)))


def steps(path, answer):
    """Verify every choice, including Fast draws outside the emitted string."""
    with np.load(path,allow_pickle=False) as archive:
        raw = dict(archive)
    n = len(raw["slot"])
    if n != answer["decisions"] or raw["ids"].shape != (n,64) or raw["logits"].shape != (n,64):
        raise ValueError("wrong number of positions")
    if np.any(np.diff(raw["forward"]) < 0) or not np.isfinite(raw["logits"]).all():
        raise ValueError("invalid order or logits")
    rng = np.random.default_rng(answer["seed"])
    prefix, chosen, trajectory = [], {}, []
    for i in range(n):
        pos = int(raw["slot"][i])
        allowed = bool(raw["open"][i])
        ids = raw["ids"][i].tolist()
        values = raw["logits"][i].astype(float)
        if pos<0 or pos in chosen or pos>481 or not 0<=min(ids)<=max(ids)<=END or START in ids:
            raise ValueError("unexpected slot or support")
        if not (allowed == (len(prefix)==pos) and len(set(ids))==64 and np.all(np.diff(values)<=0)):
            raise ValueError("visibility or support mismatch")
        prob = np.exp((values-values[0])/TEMP)
        prob /= prob.sum()
        j = min(int(np.searchsorted(np.cumsum(prob),rng.random(),side="right")),len(prob)-1)
        if ids[j] != int(raw["chosen"][i]):
            raise ValueError("failed reconstruction of seeded ordinary sample")
        confidence = float(raw["confidence"][i])
        if not allowed and (answer["model"]!="fast" or confidence<.90-2e-5 or
                            prob[0] < 1-EPSILON-2e-5 or entropy(prob)>UPPER+2e-4):
            raise ValueError("unexpected hidden choice")
        chosen[pos] = ids[j]
        while chosen.get(len(prefix),PAD) < PAD:
            prefix.append(chosen[len(prefix)])
        trajectory.append(Step(pos,allowed,prob,j,ids,int(raw["forward"][i]),confidence))
    if prefix != answer["ids"] or len(prefix) != answer["tokens"]:
        raise ValueError("mismatch with emitted transcript")
    if not answer["capped"] and chosen.get(len(prefix)) not in (PAD, END):
        raise ValueError("missing terminal")
    if "forwards" in answer:
        from research.trace_s49.steps import steps as independent
        for a,b in zip(trajectory,independent(raw,answer,include_tail=True),strict=True):
            if (a.slot,a.allowed,a.token)!=(b.slot,b.ready,b.token) or not np.array_equal(a.prob,b.prob):
                raise ValueError("S49 independent trace validator disagrees")
    return trajectory


def groups(codes, prob):
    """Push forward raw probabilities given a live projected candidate."""
    masses = Counter()
    for c,p in zip(codes,prob,strict=True):
        if c is not None and p>0:
            masses[c] += float(p)
    total = sum(masses.values())
    return {k:v/total for k,v in masses.items()}, total


def project(sequence, ids, projector):
    used = {}
    stats = Counter()
    for step in sequence:
        stats["decisions"] += 1
        stats["bits_total"] += entropy(step.prob)
        if step.slot >= len(ids):
            stats["end_and_beyond"] += 1
            continue
        if not step.allowed:
            stats["hidden"] += 1
            stats["bits_hidden"] += entropy(step.prob)
            stats["hidden_nonmodal"] += int(step.chosen>0)
            continue
        address,codes = projector(ids[:step.slot],step.ids)
        x = codes[step.chosen]
        if address in used:
            stats["spent"] += 1
            continue
        q,live = groups(codes,step.prob)
        if len(q)>1:
            stats["bits_open_projected"] += live*entropy(np.asarray(list(q.values())))
        if x is None:
            stats["invisible"] += 1
        elif len(q)<2:
            stats["single"] += 1
        else:
            used[address] = Race(step.slot,x,q)
            stats["active"] += 1
            stats["bits_active_realized"] -= math.log2(q[x])
    assert len(ids)==sum(stats[k] for k in ("active","single","invisible","spent","hidden"))
    return used,stats


def conditional(rng, trial, tokens, count, include_all=False):
    """Return conditional exponential times, one minimum shared within a raced row."""
    if trial is None:
        return {t:rng.exponential(size=count) for t in tokens}
    minimum = rng.exponential(size=count)
    out = {}
    for t in dict.fromkeys([*tokens,*(trial.probs if include_all else ())]):
        v = trial.probs.get(t,0.)*minimum
        out[t] = v if t == trial.target else v+rng.exponential(size=count)
    return out


def draw(x, used, rng, count, *, aux=None):
    """Keep the original conditional draws even when final retokenization changes IDs."""
    byrow = {}
    for j,(a,t) in enumerate(x.cells):
        byrow.setdefault(a,{})[t] = j
    u = np.empty((len(x.cells),count))
    residual = np.zeros((x.n,count))
    variance = np.zeros(x.n)
    logmass = np.zeros(x.n)
    matched = np.zeros(x.n,dtype=bool)
    stats = Counter()
    for i,(a,t) in enumerate(x.cells[:x.n]):
        trial = used.get(a)
        matched[i] = trial is not None and trial.target == t
        e = conditional(rng,trial,byrow[a],count,include_all=matched[i])
        for token,j in byrow[a].items():
            u[j] = np.exp(-e[token])
        if trial is None:
            stats["no_race"] += 1
        elif not matched[i]:
            stats["retokenized_loser" if t in trial.probs else "retokenized_other"] += 1
        else:
            stats["aligned"] += 1
            p = trial.probs[t]
            stats["winner_over_99"] += int(p>=.99)
            logmass[i] = -math.log(p)
            # Avoid cancellation when a single class has probability close to 1.
            others = [j for j in trial.probs if j!=t]
            if aux is not None:
                aux[a] = e[max(others,key=trial.probs.get)]
            rest = sum(trial.probs[j] for j in others)
            variance[i] = rest**2+sum(trial.probs[j]**2 for j in others)
            residual[i] = rest*ndtri_exp(-e[t])
            for j in others:
                residual[i] -= trial.probs[j]*ndtri_exp(-e[j])
    # Guard against inversion of tiny positive times in float64.
    stats["rounded_cells"] = int(np.count_nonzero((u<=0)|(u>=1)))
    np.clip(u,np.nextafter(0.,1.),np.nextafter(1.,0.),out=u)
    return u,matched,residual,variance,logmass,stats


def compare(x, full, sample):
    u,match,residual,variance,logmass,_ = sample
    if x is full:
        cells = u
    else:
        lookup = {pair:i for i,pair in enumerate(full.cells)}
        cells = u[np.asarray([lookup[pair] for pair in x.cells],dtype=int)]
    ordinary = evaluate(x,cells)
    n = x.n
    ok = match[:n]
    if x.wc>=MIN_WORDS and ok.any():
        exp_p = gammaincc(int(ok.sum()),-np.log1p(-cells[:n][ok]).sum(axis=0))
        oracle = ndtr(-residual[:n].sum(axis=0)/np.sqrt(variance[:n].sum()))
        exact = np.full(len(ordinary), math.exp(-logmass[:n].sum()))
    else:
        exp_p = oracle = exact = np.ones(len(ordinary))
    values = np.column_stack((ordinary, exp_p,oracle,exact))
    if not np.all(np.isfinite(values)):
        raise ArithmeticError("nonfinite p-value")
    return dict(words=x.wc,heads=x.n,aligned=int(ok.sum()),known_bits=float(logmass[:n].sum()/math.log(2)),
                counts={name:[int((values[:,i]<=a).sum()) for a in ALPHAS]
                        for i,name in enumerate(METHODS+EXTRAS)})


def documents(root):
    meta = json.loads((root/"run.json").read_bytes())
    cpu = meta.get("experiment")=="S49-C"
    if meta.get("experiment")=="S49-D":
        paths = [root/"fast.jsonl"]
    elif (root/"answers.jsonl").exists():
        paths = [root/"answers.jsonl"]
    else:
        paths = [root/"ar.jsonl",root/"fast.jsonl"]
    for path in paths:
        rows = [json.loads(s) for s in path.read_bytes().splitlines() if s.strip()]
        expected = 48 if path.name=="answers.jsonl" and not cpu else 12
        if len(rows) != expected or len({r["id"] for r in rows})!=expected:
            raise ValueError("incomplete S49 batch")
        for r in rows:
            if r["file"] != r["model"]+"-"+r["id"]+".npz" or Path(r["file"]).name != r["file"]:
                raise ValueError("unexpected file name")
            yield r, root/r["file"]


def summarize(rows, repeats=REPEATS):
    report = {}
    for g in sorted({r["family"] for r in rows}):
        rr = [r for r in rows if r["family"]==g]
        fields = sorted(set().union(*(r["info"] for r in rr)))
        out = {k:sum(r["info"].get(k,0) for r in rr) for k in fields}
        out["n"] = len(rr)
        for size in ("48","full"):
            subset = [r[size] for r in rr]
            rates = {method:(np.mean([s["counts"][method] for s in subset],axis=0)/repeats).round(6).tolist()
                     for method in METHODS+EXTRAS}
            out[size] = dict(words=sum(s["words"] for s in subset),
                             aligned=sum(s["aligned"] for s in subset),
                             heads=sum(s["heads"] for s in subset),
                             known_bits=round(sum(s["known_bits"] for s in subset),5),rates=rates)
        report[g] = out
    return report


def run(race, table, root, output):
    result = []
    projector = QwenProjector(race)
    for row,path in documents(root):
        seq = steps(path,row)
        text = race.tok.decode(row["ids"],skip_special_tokens=False).strip().rstrip("\ufffd")
        if text != row["text"]:
            raise ValueError("pinned tokenizer differs from output")
        trials,stats = project(seq,row["ids"],projector)
        rng = np.random.default_rng([46,int.from_bytes(hashlib.sha256(path.name.encode()).digest()[:8],"big")])
        observed = layout(race,table,text)
        sample = draw(observed,trials,rng,REPEATS)
        stats.update(sample[-1])
        lang,_,style = row["id"].split("-")
        partial = layout(race,table,text,48)
        result.append(dict(family="-".join((row["model"],lang,style)),file=path.name,
                           sha=hashlib.sha256(path.read_bytes()).hexdigest(),info=dict(stats),
                           full=compare(observed,observed,sample),
                           **{"48":compare(partial,observed,sample)}))
    report = summarize(result)
    output.write_text(json.dumps(dict(profile="S46-T",repeats=REPEATS,summary=report,rows=result),
                                 allow_nan=False,indent=1)+"\n")
    for g,s in report.items():
        print(g, s["full"]["heads"],s["full"]["aligned"],s["full"]["rates"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("table",type=Path)
    parser.add_argument("directory",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    race = TrackRace(tokenizer(args.tokenizer),bytes(32))
    run(race,prior(args.table),args.directory,args.output)


if __name__=="__main__":
    main()
