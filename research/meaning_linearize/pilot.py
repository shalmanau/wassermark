"""Generate S116 proposals and, separately, a full S90 comparison on the same sentences."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import time

from research.meaning_syntax.pilot import S84
from research.meaning_syntax.directed import S84_R2
from wassermark.meaning_editor import local_edit, sentences, _space_view, _restore
from wassermark.meaning_linearize import _search, _fronted_search
from wassermark.meaning_permute import permutations
from .train import dump

WIKI = "e013f3be4f43672fe7396d8f5cc9946220e98e20acee2c332cb55a09254324c1"


def inputs(paths):
    for path in paths:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest not in (S84, S84_R2, WIKI):
            registry = Path(__file__).with_name("transfer.json")
            known = json.loads(registry.read_bytes())["splits"]
            if digest not in {record["sha256"] for record in known.values()}:
                raise ValueError(f"Unknown input: {path}")
            for block in json.loads(raw):
                yield block["id"], block["family"], block["units"]
            continue
        for doc in json.loads(raw):
            if digest == WIKI:
                units = [text for _,text in sentences(doc["text"])]
                family = "wiki"
            elif doc["id"].startswith("ru-"):
                units = doc["sentences" if digest == S84 else "source"]
                family = "news" if digest == S84 else "old"
            else:
                continue
            yield doc["id"], family, units


def previous(text):
    view, index = _space_view(text)
    for proposal in permutations(view):
        restored = _restore(text, view, index, proposal, 0)
        if restored:
            yield restored[1], proposal.kind, proposal.cost, {}


def run(docs, profile, pairs, s90_cache=None, slovnet=None, fronted=False, expanded=False):
    rows = []
    summary = []
    counts = Counter()
    seen = set()
    cache = {}
    if s90_cache:
        raw = s90_cache.read_bytes()
        manifest = Path(__file__).resolve().parents[1]/"meaning_permute"/"dev.json"
        if hashlib.sha256(raw).hexdigest() != json.loads(manifest.read_bytes())["pairs_sha256"]:
            raise ValueError("Unexpected S90 reference")
        for record in json.loads(raw):
            key = record["doc"],record["sentence"]
            cache.setdefault(key, []).append(record)
    begin = time.process_time()
    parser = None
    if slovnet:
        from wassermark.meaning_linearize import _Alternative
        parser = _Alternative(slovnet)
    for doc, family, units in docs:
        n = len(rows)
        timer = time.process_time()
        local = Counter()
        for i, text in enumerate(units):
            if fronted:
                result, stats = _fronted_search(text, "ru", None, parser=parser)
                local.update(stats)
                edits = [(r.edit.text, r.edit.kind, r.edit.cost, r.audit) for r in result]
            elif profile:
                if expanded:
                    from .expanded import additions
                    result, stats = additions(text,"ru",None,profile,parser=parser)
                else:
                    result, stats = _search(text, "ru", None, profile, parser=parser) if parser else _search(text, "ru", None, profile)
                local.update(stats)
                edits = [(r.edit.text, r.edit.kind, r.edit.cost, r.audit) for r in result]
            elif cache and family == "news":
                earlier = cache.get((doc,i), [])
                if any(r["from"] != text for r in earlier):
                    raise ValueError("Mismatched cache")
                edits = [(r["to"], r["kind"], r["cost"], {}) for r in earlier]
            else:
                edits = list(previous(text))
            for alt, kind, cost, audit in edits:
                edit = local_edit(text, alt, 0, kind, cost)
                if edit is None:
                    local["incompatible"] += 1
                    continue
                tag = hashlib.sha256(alt.encode()).hexdigest()[:12]
                uid = f"{doc}/{i}/{tag}"
                if uid in seen:
                    continue
                seen.add(uid)
                rows.append(dict(id=uid, doc=doc, family=family, sentence=i, start=edit.start, end=edit.end,
                                 kind=kind, cost=cost, audit=audit, **{"from": text, "to": alt}))
        counts.update(local)
        stats = dict(id=doc, family=family, sentences=len(units), words=sum(len(t.split()) for t in units),
                     n=len(rows)-n, counts=dict(local), seconds=round(time.process_time()-timer,3))
        summary.append(stats)
        print(stats, flush=True)
    dump(pairs, rows)
    return dict(docs=summary, totals=dict(counts), words=sum(d["words"] for d in summary),
                sentences=sum(d["sentences"] for d in summary),
                pairs=len(rows), pairs_sha256=hashlib.sha256(pairs.read_bytes()).hexdigest(),
                seconds=round(time.process_time()-begin,3),
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("pairs", type=Path)
    cli.add_argument("corpora", type=Path, nargs="+")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--profile", type=Path)
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--fronted", action="store_true")
    cli.add_argument("--s90-cache", type=Path)
    cli.add_argument("--slovnet", type=Path)
    cli.add_argument("--expanded", action="store_true")
    opt = cli.parse_args()
    if opt.expanded and not opt.profile:
        raise ValueError("Additional candidates require the order profile")
    if opt.slovnet and opt.baseline:
        raise ValueError("Alternative parser not allowed for S90")
    if opt.s90_cache and not opt.baseline:
        raise ValueError("The cache is only for the S90 baseline")
    result = run(inputs(opt.corpora), opt.profile, opt.pairs, opt.s90_cache, opt.slovnet, opt.fronted, opt.expanded)
    dump(opt.output,result)
    print(result["totals"],result["words"],result["pairs"],result["seconds"])
