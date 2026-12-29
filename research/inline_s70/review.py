"""One independent session per pair. Shared identical outputs judged once."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from research.phrase_s65.review import CRITERIA
from .run import HERE, MODES, save


DIGESTS = (
    "893a9923a340c564dc3592bf198110a118520ebfed09eff8780af4f084bc38de",
    "d660e9b9db225b2e1deb3f8306ffd110f852ceaf34748fd3dfe92e4aac82b2fe",
    "11837de47eda190e19919b521d0acc483a58b13bd998a9f718512ef90d5b2834",
)
GROUPS = {"coord":(3,6),"methods":(2,5),"diffusion":(1,4)}


def lock(paths):
    rows = []
    for source,digest in zip(paths,DIGESTS,strict=True):
        data = source.read_bytes()
        assert sha256(data).hexdigest()==digest
        items = json.loads(data)
        assert len(items)==2
        for line in items:
            text = line if isinstance(line,str) else line["text"]
            rows.append(dict(id=1+len(rows),text=text))
    save(HERE/"source.json",rows)


def cases(record):
    for mode in (*MODES,"M5","T"):
        yield mode,record[mode]["stress"]
    # One optional review per source for transmission, never for a new key.
    # This schedules a review after the separate outcomes were all recorded.
    channel = record["family"]["channel"]
    for profile in ("one","agreed"):
        t = channel[profile]["trials"][0]
        if t["target"]:
            yield "family-"+profile,t["text"]
            break


def packets(runs,sources):
    by_id = {d["id"]:d["text"] for d in sources}
    items = defaultdict(list)
    for record in runs:
        i = record["id"]
        for mode,edited in cases(record):
            if edited!=by_id[i]:
                items[i,edited].append([i,mode])
    for name,pair in GROUPS.items():
        queue = [v for v in items if v[0] in pair]
        Random(707077).shuffle(queue)
        rows = [dict(id=k,source=by_id[i],candidate=t) for k,(i,t) in enumerate(queue,start=1)]
        assert len(rows)<=14
        yield name,rows,[items[v] for v in queue]


def pending(root,results,join):
    data = json.loads(results.read_text())
    source = json.loads((HERE/"source.json").read_text())
    out = []
    for name,rows,keys in packets(data,source):
        d = root/name
        if not join:
            d.mkdir(parents=True,exist_ok=False)
            (d/"RUBRIC.md").write_text(CRITERIA)
            save(d/"items.json",rows)
            print(name,len(rows))
            continue
        assert rows==json.loads((d/"items.json").read_text())
        grades = json.loads((d/"grades.json").read_text())
        for item,grade,links in zip(rows,grades,keys,strict=True):
            assert grade["id"]==item["id"]
            code = grade["grade"]
            note = grade.get("note","")
            assert len(code)==3 and set(code)<=set("01") and (code=="111" or note.strip())
            out.append(dict(links=links,grade=code,note=note))
    if join:
        save(HERE/"grades.json",out)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action",choices=("lock","blind","join"))
    cli.add_argument("files",type=Path,nargs="+")
    args = cli.parse_args()
    if args.action=="lock":
        lock(args.files)
    else:
        folder,results = args.files
        pending(folder,results,args.action=="join")
