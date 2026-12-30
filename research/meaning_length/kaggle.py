"""Private CPU notebook extracting only public, pre-specified grammar proposals."""
from pathlib import Path
import time,hashlib
import json
from dataclasses import asdict
from urllib.request import urlopen
from concurrent.futures import ProcessPoolExecutor
from wassermark.meaning_editor import Editor
from wassermark.meaning_syntax import _MODELS

ASSETS=Path('/kaggle/temp/inference')
DATA=Path(__file__).parents[2]/'articles.json'
REV='17d6bbfb7f138f9ba2cf04692f15d892becf0246'


def prepare():
    parser=ASSETS/'parser'
    parser.mkdir(exist_ok=True,parents=True)
    name,digest=_MODELS['ru']
    path=parser/name
    url=f'https://raw.githubusercontent.com/jwijffels/udpipe.models.ud.2.5/{REV}/inst/udpipe-ud-2.5-191206/{path.stem}-ud-2.5-191206.udpipe'
    for i in range(3):
        try:
            with urlopen(url,timeout=70) as stream:
                binary=stream.read()
            if hashlib.sha256(binary).hexdigest()!=digest:raise ValueError('digest')
            path.write_bytes(binary)
            return
        except (OSError,ValueError) as e:
            print(type(e).__name__,i,flush=True)
    raise RuntimeError('No verified model')


def collect(row):
    t=time.monotonic()
    text=row['text']
    assert hashlib.sha256(text.encode()).hexdigest()==row['sha256']
    editor=Editor(ASSETS,threads=1)
    edits=[asdict(e) for e in editor.fast_edits(text,t+180)]
    return dict(id=row['id'],edits=edits,seconds=round(time.monotonic()-t,3))


def main():
    start=time.monotonic()
    prepare()
    rows=json.loads(DATA.read_text())
    with ProcessPoolExecutor(max_workers=2) as pool,Path('edits.jsonl').open('w') as stream:
        for i,rec in enumerate(pool.map(collect,rows)):
            print(json.dumps(rec,ensure_ascii=False),file=stream,flush=True)
            print(i,rec['id'],len(rec['edits']),rec['seconds'],flush=True)
    Path('timing.json').write_text(json.dumps(dict(seconds=round(time.monotonic()-start,3),n=len(rows)))+'\n')


if __name__=='__main__':main()
