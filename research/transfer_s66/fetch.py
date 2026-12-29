"""Download four public, versioned control splits to a scratch directory."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import requests

SOURCES={
    'gazeta':('IlyaGusev/gazeta','c4d8e46f79e17c4a864a320e6773436dc28fddd8',
              'default/validation/0000.parquet','text','ru'),
    'sberquad':('kuznetsoffandrey/sberquad','deb870ee29b280657470f2c3851e9b23899fdbc3',
                'sberquad/train-00000-of-00001.parquet','context','ru'),
    'squad':('rajpurkar/squad','7b6d24c440a36b6815f21b70d25016731768db1f',
             'plain_text/train-00000-of-00001.parquet','context','en'),
    'cnn':('abisee/cnn_dailymail','96df5e686bee6baa90b8bee7c28b81fa3fa6223d',
           '3.0.0/test-00000-of-00001.parquet','article','en'),
}

def path(base,name):
    return base/(name+".parquet")


def download(base):
    import pyarrow.parquet as pq
    base.mkdir(exist_ok=True,parents=True)
    stats={}
    for name,(owner,rev,remote,field,lang) in SOURCES.items():
        dest=path(base,name)
        url=f"https://huggingface.co/datasets/{owner}/resolve/{rev}/{remote}"
        if not dest.exists():
            try:
                with requests.get(url,timeout=(20,90),stream=True) as resp:
                    print(name,resp.status_code,flush=True)
                    resp.raise_for_status()
                    tmp=dest.with_suffix(".part")
                    with tmp.open("wb") as out:
                        for chunk in resp.iter_content(2**19):
                            out.write(chunk)
                    pq.ParquetFile(tmp)
                    tmp.rename(dest)
            except Exception as exc:
                # A redirect can include signed parameters. Do not retain URL details.
                raise RuntimeError(f"unable to load {name}: {type(exc).__name__}") from None
        file=pq.ParquetFile(dest)
        if field not in file.schema.names:
            raise ValueError(f"{name}: wrong column name")
        digest=sha256(dest.read_bytes()).hexdigest()
        stats[name]=dict(lang=lang,url=url,column=field,rows=file.metadata.num_rows,sha256=digest)
        print(name,field,file.metadata.num_rows,digest,flush=True)
    stored=Path(__file__).with_name("sources.json")
    if stored.exists() and json.loads(stored.read_bytes())!=stats:
        raise ValueError("control files changed")
    (base/"sources.json").write_text(json.dumps(stats,sort_keys=True,indent=2)+"\n")

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    download(cli.parse_args().base)
