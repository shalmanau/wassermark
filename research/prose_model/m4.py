"""Reproducible directed-tree capacity check on fixture IDs, including failures."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

from wassermark.wordcode import words
from .combine import DIGEST, summarize
from .trees import TreeEditor


def group(source,parser):
    start=time.monotonic()
    editor=TreeEditor(parser)
    grids=editor.sets(source)
    parse=time.monotonic()-start
    stats={}
    for k,g in grids.items():
        stats[k]=summarize(g)
    return dict(words=len(words(source)),parses=len(editor.cache),proposed=editor.attempted,
                passed=editor.accepted,name_expansions=editor.forms,truncated=editor.truncated,
                seconds=dict(grammar=parse,total=time.monotonic()-start),profiles=stats)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("parser",type=Path)
    args=parser.parse_args()
    from research.prose_variants.syntax import Syntax
    start=time.monotonic()
    ud=Syntax(args.parser)
    load=time.monotonic()-start
    directory=Path(__file__).parent
    data=(directory.parent/"prose_variants"/"withheld.json").read_bytes()
    if sha256(data).hexdigest()!=DIGEST:
        raise ValueError("fixed synthetic inputs required")
    results={}
    for item in json.loads(data):
        result=results[item["id"]]=group(item["text"],ud)
        print(item["id"],result["words"],result["seconds"],result["name_expansions"],
              {k:(r["raw"],r["limited"],r["vectors"]) for k,r in result["profiles"].items()},flush=True)
    record=dict(profile="S56-M4",digest=DIGEST,results=results,load=load,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (directory/"m4.json").write_text(json.dumps(record,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
