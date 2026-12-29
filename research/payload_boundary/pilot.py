"""S38-G. Blind grades first. Downstream evaluation is reproducible from answers alone."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import statistics

from research.payload_boundary.collect import Source, collect
from research.payload_boundary.evaluate import WIDTHS, calibration, group, label, signal
from research.payload_boundary.negative import HERE, sha
from research.payload_boundary.reader import Double, ALPHAS, MODES, secret
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import ProsePayload
from wassermark.wordcode import words

MODE = {"plain":"plain","local":"presence","local8":"8","local16":"16"}


def reviewed(root, vocab, ballots):
    from research.payload_boundary.blind import archive, ratings
    rows, meta = archive(root, vocab)
    panel, proofs = ratings(ballots, rows)
    manifest = root.parent/"source_manifest.json"
    provenance = dict(meta=meta,run_sha=sha(root/"run.json"),archive_sha=sha(root/"ar.jsonl"),
                      source_manifest_sha=sha(manifest) if manifest.exists() else None,
                      grades=proofs)
    items = []
    for (i,arm),r in sorted(rows.items()):
        g,e = panel[i,arm]
        items.append(dict(r,grade=g,natural=e))
    return dict(provenance=provenance,answers=items)


def read_all(raw,tok):
    from research.payload_boundary.blind import require
    from research.payload_boundary.workload import jobs
    stamps = {(r["source"],r["arm"]):r for r in jobs()}
    entries = raw["answers"]
    require(len(entries)==len(stamps)==48,"missing answer")
    law = Double()
    records = []
    for item in entries:
        i,arm = item["source"],item["arm"]
        expected = stamps.pop((i,arm))
        require(all(item[k]==v for k,v in expected.items() if k not in ("system","prompt")),
                "answer changed")
        require(tok.decode(item["ids"]).strip().rstrip("\ufffd")==item["text"],"token mismatch")
        if item["natural"] is not None:
            a,b = words(item["text"]),words(item["natural"])
            require(len(a)==len(b) and sum(x!=y for x,y in zip(a,b,strict=True))==1,"edit mismatch")
        source = Source("S38-G",i,MODE[arm],item["key"],item["payload"],item["text"],
                        item["natural"],item["grade"]=="1111")
        profile = ProsePayload(tok,secret(item["key"]))
        records.append(collect(source,profile,law))
    return records


def telemetry(rows):
    n = len(rows)
    sec = sum(r["seconds"] for r in rows)
    count = sum(r["tokens"] for r in rows)
    return dict(n=n,strict=sum(r["grade"]=="1111" for r in rows),
                quality=[sum(r["grade"][i]=="1" for r in rows) for i in range(4)],
                capped=sum(r["capped"] for r in rows),missing=sum(r["natural"] is None for r in rows),
                median_words=statistics.median(len(words(r["text"])) for r in rows),
                median_seconds=statistics.median(r["seconds"] for r in rows),
                ids=count,seconds=sec,ms_per_id=sec*1000/max(1,count),
                sampler_s=sum(r["sampler"] for r in rows),
                aligned=sum(r["aligned"] for r in rows),raced=sum(r["raced"] for r in rows),
                entropy=sum(r["entropy"]*r["decisions"] for r in rows)/sum(r["decisions"] for r in rows))


def joint(rows, method, level):
    c = Counter()
    for r in rows:
        first = label(r,"clean",method,level)
        second = label(r,"natural",method,level)
        passed = first==second=="right"
        c.update(dict(n=1,both=int(passed),strict_both=int(passed and r["info"]["strict"]),
                      any_wrong=int(first.startswith("wrong") or second.startswith("wrong")),
                      missing=int(second=="missing")))
    return c


def pair_test(rows,m,a):
    # Reuse the common exact sign test on the compound endpoint. The signed
    # differences are in {-2,...,2}. One independent sign per question.
    import itertools
    by_q = Counter()
    by_b = Counter()
    gains = losses = new_wrong = 0
    for r in rows:
        x = tuple(label(r,k,"A",a) for k in ("clean","natural"))
        y = tuple(label(r,k,m,a) for k in ("clean","natural"))
        d = int(y==("right","right"))-int(x==("right","right"))
        gains += int(d==1)
        losses += int(d==-1)
        by_q[r["info"]["question"]] += d
        by_b[r["info"]["arm"]] += d
        new_wrong += sum(v.startswith("wrong") and not u.startswith("wrong")
                         for u,v in zip(x,y,strict=True))
    if len(by_q)!=12 or len(rows)!=24 or set(by_b)!=set(WIDTHS):
        raise ValueError("the primary endpoint requires all 24 answers")
    v = [by_q[i] for i in range(12)]
    extreme = sum(sum(t*x for t,x in zip(signs,v,strict=True))>=sum(v)
                  for signs in itertools.product((-1,1),repeat=12))
    p = extreme/4096.
    return dict(blocks=v,by_width=by_b,gains=gains,losses=losses,
                new_wrong=new_wrong,more_extreme_or_equal=extreme,p=p,
                passed=sum(v)>=4 and min(by_b.values())>=0 and p<=.05 and new_wrong==0)


def analyze(archive, records, neg):
    arms = {}
    for channel,b in MODE.items():
        subset = [r for r in records if r["info"]["arm"]==b]
        samples = [r for r in archive["answers"] if r["arm"]==channel]
        arms[b] = dict(telemetry=telemetry(samples),outcomes=group(subset),
                       joint={str(a):{m:joint(subset,m,a) for m in MODES} for a in ALPHAS})
    marked = [r for r in records if r["info"]["arm"] in WIDTHS]
    tests = {str(a):{m:pair_test(marked,m,a) for m in ("H","D")} for a in ALPHAS}
    all_pairs = {str(a):{m:joint(marked,m,a) for m in MODES} for a in ALPHAS}
    known8 = calibration([r for r in marked if r["info"]["arm"]=="8"],neg)
    reference = known8["0.01"]
    guarded = all(reference["H"][v]["guard_right"]>reference["A"][v]["guard_right"]
                  for v in ("clean","natural"))
    no_over = not any(z["method"]=="H" and z["rule"]=="guard" and z["p216"]<.05
                      for z in neg["observations"])
    criteria = dict(confirm=tests["0.01"]["H"]["passed"],guarded_known8=guarded and no_over)
    plain = arms["plain"]
    for b in WIDTHS:
        t = arms[b]["joint"]["0.01"]["H"]
        criteria["quality_"+b] = (t["both"]>=6 and t["strict_both"]>=4 and t["any_wrong"]==0 and
                    arms[b]["telemetry"]["strict"]>=plain["telemetry"]["strict"]-2 and
                    not plain["outcomes"]["0.01"]["H"]["clean"]["false"])
    return dict(arms=arms,primary=tests["0.01"]["H"],criteria=criteria,
                marked=group(marked),joint=all_pairs,comparisons=tests,known8=known8,signal=signal(marked))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vocab",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--collect",nargs=2,type=Path,metavar=("ARCHIVE","BALLOTS"))
    parser.add_argument("--input",type=Path,default=HERE/"gpu_answers.json")
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    if opt.collect:
        archive = reviewed(opt.collect[0], opt.vocab, opt.collect[1])
        (opt.out/"gpu_answers.json").write_text(json.dumps(archive,ensure_ascii=False,indent=2)+"\n")
    else:
        archive = json.loads(opt.input.read_bytes())
    records = read_all(archive,vocabulary(opt.vocab))
    raw = json.dumps(records,separators=(",",":")).encode()
    (opt.out/"gpu_decisions.json.gz").write_bytes(gzip.compress(raw,mtime=0))
    stats = analyze(archive,records,json.loads((HERE/"gpu_negative.json").read_bytes()))
    (opt.out/"gpu_results.json").write_text(json.dumps(stats,indent=2)+"\n")
    print("S38-G",stats["primary"],stats["criteria"])


if __name__=="__main__":
    main()
