"""Screen on old approved fiction and a separate public, non-released press sample."""
from __future__ import annotations

import argparse
import json
from itertools import islice
from math import prod
from pathlib import Path
import resource
from time import process_time
import unicodedata

from research.prose_topics.measure import public,END,BAD,CYR,WORD
from wassermark.wordcode import words
from .law import costs
from .morph import Editor


def longer(t):
    if not t:
        return None
    t = unicodedata.normalize("NFKC",t.strip())
    for mark in END.finditer(t):
        span = t[:mark.end()]
        seq = WORD.findall(span)
        if len(seq)>=180:
            if len(seq)<=320 and not BAD.search(span) and sum(bool(CYR.fullmatch(w)) for w in seq)>=.8*len(seq):
                return span
            return None
    return None


def press(home):
    # Prefer paragraphs without direct speech, then larger dataset indices.
    chosen = []
    for i,text in enumerate(public(home,"gazeta")):
        s = longer(text)
        if s and not any(s==entry[2] for entry in chosen):
            penalty = int(any(z in s for z in ('"', "«","»","“","”","„")))
            chosen.append((penalty,i,s))
            chosen = sorted(chosen,key=lambda d:(d[0],-d[1]))[:12]
    for _,i,s in chosen:
        yield "gazeta",i,s


def sources(home):
    path = Path(__file__).parent.parent/"inline_s70"/"source.json"
    for r in json.loads(path.read_text()):
        yield "old",r["id"],r["text"]
    yield from press(home)


def audit(editor,source,i,text):
    start = process_time()
    table,stats = editor.document(text)
    n = len(words(text))
    res = {}
    for mode,groups in table.items():
        widths = list(map(len,groups))
        charged = costs([[v.edits for v in group] for group in groups],n//4)
        res[mode] = dict(widths=widths,full=prod(widths),count=sum(charged.values()))
    print(source,i,n,[res[k]["count"] for k in res],flush=True)
    return dict(source=source,index=i,length=n,rows=len(table["F"]),stats=stats,
                result=res,cpu=round(process_time()-start,5))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("natasha","udpipe","order","public","out"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    start = process_time()
    editor = Editor(args.natasha,args.udpipe,args.order)
    load = process_time()-start
    rows = [audit(editor,*record) for record in sources(args.public)]
    data = dict(load_cpu=round(load,4),total_cpu=round(process_time()-start,3),
                max_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,documents=rows)
    args.out.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
