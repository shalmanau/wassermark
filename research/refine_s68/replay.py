"""Re-address both writer and reader in a conditional S49 replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from research.trace_s49.audit import check_text, verify_rows
from research.trace_s49.blind import read
from research.word_pivots.replay import Posterior, REPEATS, STAGES, all_edges, label
from research.word_pivots.batch import ALPHAS, RULES
from wassermark.lexical_pivot import Lexicon
from wassermark.pivot_sampling import Projection
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words
from .edits import RULE_NAMES, accepted, envelope, needed, relabel
from .graphs import HERE, frequent, save

S49 = HERE.parent/"trace_s49"
WRITER = {"H":"H", "mask":"H", "triple":"triple", "split":"split", "first":"split", "max":"split"}


def draws(item, records, lex, project, common, stage, repeats=REPEATS):
    terms, edges = lex.edges(item["text"])
    seq = [(t,lex.path(t)[0]) for t in terms]
    old = {e for edge in all_edges(edges) for e in edge.features()}
    support = {"H":old, **{r:needed(seq,r,common) for r in ("split","triple")}}
    posts = {k:Posterior(v) for k,v in support.items()}
    for i, step in enumerate(records):
        if not step.ready:
            continue
        events = project.project(step.prefix,step.options)[2]
        prefix = words(project.tok.decode(step.prefix,skip_special_tokens=False))
        for mode, post in posts.items():
            current = events if mode == "H" else relabel(events,prefix,mode,common)
            post.visit(i, current, step.prob, step.selected)
    ident = stage+"/"+item["model"]+"/"+item["id"]
    seed = int.from_bytes(hashlib.sha256(ident.encode()).digest()[:8],"big")
    rng = np.random.default_rng([501007,seed])
    times = rng.exponential(size=(len(records),repeats))
    new = set.union(*support.values()) - old
    # Keep historical random times and residuals. Use a single new independent
    # draw per additional label, shared across paired counterfactual readers.
    noise = {e:rng.exponential(size=repeats) for e in sorted(old)}
    noise.update({e:rng.exponential(size=repeats) for e in sorted(new)})
    return seq, {k:post.simulate(times,noise,reuse=True) for k,post in posts.items()}


def evaluate(item, records, lex, project, common, stage, prior, levels=None):
    if (item["model"],item["id"]) != (prior["model"],prior["id"]):
        raise ValueError("unexpected question or order")
    seq, tables = draws(item,records,lex,project,common,stage)
    matched, values = {}, {}
    for mode in RULE_NAMES:
        env = envelope(seq,mode,common,tables[WRITER[mode]],REPEATS)
        n = next(iter(env["clean"]))
        tests = accepted(env,len(seq))
        row = dict(n=n, raw=label(tests))
        if mode in ("H","mask"):
            ref = prior["values"][mode]
            if row["n"] != ref["n"] or row["raw"] != ref["raw"]:
                raise ArithmeticError(f"S62 {mode} failed to reproduce")
        else:
            row["matched"] = {
                name:label(tests & before) for name,before in matched.items()
            }
        if levels is not None:
            row["adjusted"] = {
                str(key):label(accepted(env,len(seq),[cut[str(a)] for a in ALPHAS]))
                for key,cut in levels[mode].items()}
        if mode in ("H","mask","triple"):
            matched[mode] = tests
        values[mode] = row
    if values["first"]["n"] != values["H"]["n"] or values["max"]["n"] != values["H"]["n"]:
        raise ArithmeticError("changed base group count")
    return dict(model=item["model"],id=item["id"],words=len(seq),values=values)


def packet(stage, root=S49):
    base = root/"evidence"/stage
    manifest = json.loads((root/("audit_"+stage+".json")).read_text())["files"]
    for file, sha in manifest.items():
        if hashlib.sha256((base/file).read_bytes()).hexdigest() != sha:
            raise ValueError("S49 evidence changed")
    for stem in STAGES[stage]:
        for row in read(base/(stem+".jsonl")):
            yield base, row


def summary(rows):
    groups = {}
    for row in rows:
        mode = "-".join((row["stage"],row["model"],row["id"][:2],row["id"].split("-")[-1]))
        groups.setdefault(mode,[]).append(row)
    result = {}
    for mode, group in groups.items():
        if len(group) != 12:
            raise ValueError("incomplete answer panel")
        response = dict(words=sum(item["words"] for item in group), methods={})
        for rule in RULE_NAMES:
            subset = [r["values"][rule] for r in group]
            stats = {"units":sum(v["n"] for v in subset)}
            for a in map(str,ALPHAS):
                stats[a] = {k:sum(v["raw"][a][k] for v in subset)/(REPEATS*len(subset)) for k in RULES}
                if "adjusted" in subset[0]:
                    stats[a]["rank"] = {k:float(np.mean([d[a][k] for v in subset
                                         for d in v["adjusted"].values()])/REPEATS) for k in RULES}
            response["methods"][rule] = stats
        result[mode] = response
    return result


def run(lists, tokenizer, out, *, thresholds=None):
    tok = vocabulary(tokenizer)
    lex = Lexicon(tok)
    project = Projection(tok)
    questions = {r["id"]:r for r in read(S49/"questions.jsonl")}
    blocks = {lang:frequent(lists,lang) for lang in ("ru","en")}
    levels = None if thresholds is None else json.loads(thresholds.read_bytes())
    existing = json.loads(out.read_bytes())["rows"] if out.exists() else []
    rows = []
    for stage in STAGES:
        ref = json.loads((HERE.parent/"conditional_pivot_s62"/"beta"/(stage+".json")).read_bytes())
        if ref["repeats"] != REPEATS:
            raise ValueError("wrong number of draws")
        for (root, item), prior in zip(packet(stage),ref["rows"],strict=True):
            check_text(tok,item,questions[item["id"]])
            lang = item["id"][:2]
            if len(rows) < len(existing):
                v = existing[len(rows)]
                if any(v[k] != item[k] for k in ("id","model")) or v["stage"] != stage:
                    raise ValueError("different task resumed")
                if ("adjusted" in v["values"]["H"]) != (levels is not None):
                    raise ValueError("threshold mode mismatch")
                rows.append(v)
                continue
            start = time.process_time()
            with np.load(root/item["file"],allow_pickle=False) as data:
                history = verify_rows(data,item)
            equal = levels[lang] if levels is not None else None
            v = evaluate(item,history,lex,project,blocks[lang],stage,prior,equal)
            rows.append(dict(v,stage=stage))
            print(len(rows),stage,item["file"],round(time.process_time()-start,2),
                  [v["values"][k]["raw"]["0.01"]["worst"] for k in RULE_NAMES],flush=True)
            if len(rows) % 4 == 0:
                save(out,dict(repeats=REPEATS,rows=rows))
    if len(rows) != 96 or len(existing)>len(rows):
        raise ValueError("unexpected number of answers")
    save(out,dict(repeats=REPEATS,rows=rows,summary=summary(rows)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("lists", type=Path)
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--thresholds", type=Path)
    run(**vars(cli.parse_args()))
