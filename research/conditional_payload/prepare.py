"""Fresh long reserve rows for S22h-G, excluding all earlier R2 and B5 groups."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from research.qwen.prepare import EXCLUDE, normalize, read


HERE = Path(__file__).parent
B5_HASH = "cd5b0c7acefe3995ed3184957db98b5b5024de43a066713903b8d6f940ba1c19"


def checked(path,digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError(f"source mismatch {path.name}")
    return [json.loads(x) for x in raw.splitlines()]


def prepare(scratch,out):
    base = scratch/"edits-v1"
    r2 = json.loads((HERE.parent/"length/sources.json").read_bytes())["files"]
    reserve = json.loads((HERE.parent/"qwen/sources.json").read_bytes())["files"]["reserve"]
    source = checked(scratch/"sciq/reserve.jsonl",reserve["sha256"])
    old = checked(base/"b5_train.jsonl",B5_HASH)
    for name,v in r2.items():
        old.extend(checked(base/f"r2/{name}.jsonl",v["sha256"]))
    seen_id = {r["source"] for r in old}
    seen_q = {normalize(r["prompt"]) for r in old}
    seen_detail = {normalize(r["support"]) for r in old}
    if len(seen_id)!=114:
        raise ValueError("unexpected historical overlap")
    training = read(scratch/"data/sciq","train")
    chosen,positions = [],[]
    for i,r in enumerate(source[500:],500):
        record = training[int(r["source"].rsplit("/",1)[1])]
        if r["prompt"]!=record["question"].strip() or r["answer"]!=record["correct_answer"].strip():
            raise ValueError("prompt not derived from training split")
        text = " ".join((record["support"] or "").split())
        if not (230<=len(text.split())<=390) or EXCLUDE.search(text) or EXCLUDE.search(r["prompt"]):
            continue
        if " "+normalize(r["answer"])+" " not in " "+normalize(text)+" ":
            continue
        if r["source"] in seen_id or normalize(r["prompt"]) in seen_q or normalize(text) in seen_detail:
            continue
        seen_id.add(r["source"])
        seen_q.add(normalize(r["prompt"]))
        seen_detail.add(normalize(text))
        chosen.append(dict(**r,support=text))
        positions.append(i)
        if len(chosen)==24:
            break
    if len(chosen)!=24:
        raise ValueError("not enough independent questions")
    raw = "".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in chosen).encode()
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_bytes(raw)
    print("bytes",len(raw),"sha256",hashlib.sha256(raw).hexdigest(),"indices",positions)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    prepare(args.scratch,args.out)
