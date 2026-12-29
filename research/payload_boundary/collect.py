"""Re-read four archived series. Publish event totals and decisions, without prompts."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import time

from research.payload_boundary.reader import Double, MODES, layout, read, secret, widths
from research.payload_boundary.negative import HERE, LIMIT, sha
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import ProsePayload
from wassermark.wordcode import lexical_text


@dataclass
class Source:
    channel: str
    question: int
    arm: str
    key: int
    value: int | None
    text: str
    natural: str | None = None
    strict: bool | None = None

    @property
    def russian(self):
        return self.channel in ("R4-Qwen","D4d-fixed","D4d-cool","S38-G")

    @property
    def bits(self):
        return int(self.arm) if self.arm.isdecimal() else 0


def load(root, ballots):
    from research.gfusion.cross_score import grades
    import hashlib

    folder = HERE.parent
    ordinary = folder/"ordinary_prose/answers.json"
    r4 = json.loads(ordinary.read_bytes())
    for r in r4:
        if hashlib.sha256(r["text"].encode()).hexdigest() != r["sha256"]:
            raise ValueError("unexpected R4 reply")
        yield Source("R4-Qwen" if r["model"]=="ar4" else "R4-Fast",r["question"],
                     r["arm"],r["key"],r["value"],r["text"],r["natural"],r["grade"]=="1111")

    data = root/"gfusion-cross-v1/gfusion-cross"
    control = json.loads((folder/"gfusion/cross_result.json").read_bytes())
    if sha(data/"run.json")!=control["run_sha256"]:
        raise ValueError("unexpected D4d run")
    rows = {}
    for stamp in json.loads((data/"run.json").read_bytes())["rows"]:
        i,p,a = stamp["index"], stamp["profile"], stamp["arm"]
        r = json.loads((data/f"{i}-{p}-{a}.json").read_bytes())
        if any(r[k] != v for k,v in stamp.items()):
            raise ValueError("D4d stamp mismatch")
        rows[i,p,a] = r
    panel, proof = grades(ballots, rows)
    if proof != control["grades"] or len(rows) != 48:
        raise ValueError("D4d blind review mismatch")
    for (i,p,a),r in sorted(rows.items()):
        g,e = panel[i,p,a]
        yield Source("D4d-"+p,i,a,r["key"],r["payload"],r["text"],e,g=="1111")

    for name, run, info, field in (
        ("R3","grounded-prose-v1/r3","grounded_prose/results.json","inputs"),
        ("S22","s22h-prose-v1/s22h","conditional_payload/confirm.json","hashes")
    ):
        summary = json.loads((folder/info).read_bytes())
        spec = summary[field]
        quality = summary["models" if name=="R3" else "quality"]
        for model in ("ar","fast"):
            src = root/run/(model+".jsonl")
            if sha(src)!=spec[model]:
                raise ValueError("unexpected active record")
            q = {}
            translate = {"local":"presence","plain":"plain","local8":"8","local16":"16"}
            for line in src.read_bytes().splitlines():
                r = json.loads(line)
                if r["arm"]=="clockmark":
                    continue
                i = q.setdefault(r["source"],len(q))
                g = quality[model][r["arm"]]["grades"][i]
                yield Source(name+"-"+model,i,translate[r["arm"]],r["key"],r["payload"],r["text"],
                             strict=g.startswith("22"))


def compact(d):
    return [int(d.guess), float(d.p), int(d.tied), int(d.units)]


def collect(source, profile, law):
    if source.russian:
        from research.gfusion.scoring import variants as fn
    else:
        from research.paired_prose.evaluate import variants as fn

    b, v = source.bits, source.value
    if b and not (isinstance(v,int) and 0<=v<2**b):
        raise ValueError("missing true number")
    info = dict(group=source.channel,ru=source.russian,question=source.question,
                arm=source.arm,seed=source.key,truth=v,strict=source.strict)
    raw = source.text
    views = dict(clean=raw,typed=lexical_text(raw).upper().replace(" ","   "))
    if source.natural is not None:
        views["natural"] = source.natural
    views.update({name:s for name,s in fn(raw,profile.local) if name.startswith("forced_")})
    if sum(name.startswith("forced_") for name in views) != 5:
        raise ValueError("all five BPE changes are required")

    obs, known160 = {}, {}
    for name, body in views.items():
        x = layout(profile.local.tok,body)
        panel, score = read(profile,x,law,truth=(b,v))
        if name=="clean":
            if panel["A"] != profile.candidates(raw):
                raise ValueError("baseline changed")
            info.update(wc=x.wc,n=x.n,signal=score)
            initial = panel
            base = x
        elif name=="typed":
            if panel != initial:
                raise ValueError("canonical retyping changed results")
            continue
        else:
            if x.wc != base.wc:
                raise ValueError("edit changed the number of words")
            if name.startswith("forced_") and base.n and x.n==base.n:
                raise ValueError("edit failed to change number of BPE")
        obs[name] = [compact(panel["A"][0])]+[
            [compact(panel[m][8]),compact(panel[m][16])] for m in MODES]
        if source.russian and b==8 and name in ("clean","natural"):
            y = layout(profile.local.tok,body,limit=LIMIT)
            c, _ = widths(profile,y,8,law)
            known160[name] = [compact(c[m]) for m in MODES]
    return dict(info=info,obs=obs,known160=known160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vocab","results","ballots","output"):
        parser.add_argument(name,type=Path)
    opt = parser.parse_args()
    tok = vocabulary(opt.vocab)
    law = Double()
    readers, records = {}, []
    src = list(load(opt.results,opt.ballots))
    if len(src)!=288:
        raise ValueError(f"{len(src)} archived sources")
    tic = time.perf_counter()
    for i,source in enumerate(src):
        if source.key not in readers:
            readers[source.key] = ProsePayload(tok,secret(source.key))
        records.append(collect(source,readers[source.key],law))
        if (i+1)%24==0:
            print("processed",i+1,round(time.perf_counter()-tic,2),flush=True)
    raw = json.dumps(records,separators=(",",":")).encode()
    opt.output.write_bytes(gzip.compress(raw,mtime=0))
    print("S38 positive archive ready",sha(opt.output),flush=True)


if __name__=="__main__":
    main()
