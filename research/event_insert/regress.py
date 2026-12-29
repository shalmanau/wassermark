"""Replay all prespecified S23c+ shapes and text edits with the new encoder."""
from pathlib import Path
import json
from research.aligned_entities.run_plus import mixed,two,texts,KEYS


def run(filename=None):
    merged=[mixed(n,seed,version='insert') for n in range(2,9) for seed in KEYS]
    twice=[two(seed,version='insert') for seed in KEYS]
    print('tables',twice,flush=True)
    records=[]
    for n in range(2,9):
        for lang in ('ru','en'):
            row=texts(n,lang,version='insert')
            records.append(row)
            print(n,lang,row['counts'],row['ms'][:2],flush=True)
    (Path(filename) if filename else Path(__file__).with_suffix('.json')).write_text(json.dumps(
        dict(mixed=merged,two=twice,items=records),ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    import sys
    run(*sys.argv[1:])
