"""Prespecified secondary D4d check. Reuse its independent original decisions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource

from research.gfusion import cross, cross_score, cross_extra
from research.sender_check.evaluate import describe,require
from research.sender_check.replace_run import details,summary
from research.sender_check.replacement import ReplacementCheck,LEVELS
from wassermark.combined import CombinedKey,CombinedReader

D4 = Path(__file__).parents[1]/"gfusion"


def run(folder,gfusion,qwen,ballots,out):
    expected = json.loads((D4/"cross_result.json").read_text())
    archive = json.loads((D4/"cross_extra.json").read_text())
    _,rows,questions,tok = cross_score.load(folder,gfusion,qwen)
    grades,proof = cross_score.grades(ballots,rows)
    packets = cross_score.packet(rows,questions,ballots,check_only=True)
    require(expected["run_sha256"]==cross_score.digest(folder/"run.json")
            and expected["grades"]==proof and expected["packets"]==packets
            and archive["primary"]==cross_score.digest(D4/"cross_result.json"),
            "D4d inputs changed")
    readers = {k:CombinedReader(tok,CombinedKey.demo(k)) for k in cross.KEYS}
    checks = {k:ReplacementCheck(reader.prose) for k,reader in readers.items()}
    records = []
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for p in cross.PROFILES:
        for a in cross.ARMS:
            if a=="plain":
                continue
            batch = []
            for i in range(6):
                key = (i,p,a)
                row = cross_extra.normalized(rows[key],grades[key])
                row["model"] = p
                reader = readers[row["key"]]
                if reader.prose.detect(row["text"],alpha=.01).detected:
                    ref = cross_extra.r4.results(row,reader)
                else:
                    ref = {"outcomes":{"S5/"+str(x):{"clean":{"absent":1}} for x in LEVELS}}
                batch.append(details(checks[row["key"]],row,ref))
            for x in map(str,LEVELS):
                tests = archive["groups"][p][a]["tests"]["S5/"+x]
                require(sum(x in r["report"] for r in batch)==tests["clean"].get("right",0),
                        "different original decisions")
                require(sum(r["report"][x]["delete"] for r in batch if x in r["report"])==
                        tests["every"]["all"],"different deletion decisions")
            records.extend(batch)
            print(p,a,"ok",flush=True)
    stats,checked = summary(records)
    initial = [r for r in records if r["report"]]
    result = dict(primary=archive["primary"],k=6,n=len(records),
                  ms=describe([r["ms"] for r in initial]),
                  rss_before_kib=rss,rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  validation=checked,groups=stats,records=records)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["ms"],checked,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","gfusion","qwen","ballots","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
