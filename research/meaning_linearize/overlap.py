"""Exact marginal gain vs S90 on every sentence for which S116 proposes an edit.

All other sentences contribute zero to differences in counts, positions and
within-sentence formal capacity. No S90 total for the whole corpus is reported.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import time

from wassermark.meaning_editor import local_edit
from .paired import labelled
from .pilot import previous
from .train import dump


def intersections(rows, work, name):
    distinct = {(r["doc"],r["sentence"]):(r["from"],r["family"]) for r in rows}
    pairs = []
    seen = set()
    started = time.process_time()
    for (doc,i),(source,family) in distinct.items():
        for text,kind,cost,_ in previous(source):
            edit = local_edit(source,text,0,kind,cost)
            if not edit:
                continue
            uid = f"{doc}/{i}/"+sha256(text.encode()).hexdigest()[:12]
            if uid in seen:
                continue
            seen.add(uid)
            pairs.append(dict(id=uid,doc=doc,family=family,sentence=i,start=edit.start,end=edit.end,
                              kind=kind,cost=cost,audit={},**{"from":source,"to":text}))
    path = work/(name+".json")
    dump(path,pairs)
    return dict(scope="only_s116_candidate_sentences",sentences=len(distinct), pairs=len(pairs),
                seconds=round(time.process_time()-started,3),
                pairs_sha256=sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("work",type=Path)
    cli.add_argument("tags",nargs="+")
    opt = cli.parse_args()
    for tag in opt.tags:
        rows, _ = labelled(opt.folder,opt.work,tag+"-joined")
        output = tag+"-ref"
        stats = intersections(rows,opt.work,output)
        dump(opt.folder/(output+".json"),stats)
        print(tag,stats,flush=True)
