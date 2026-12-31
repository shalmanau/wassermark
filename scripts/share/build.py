"""Generate a client-only demo with the native protocol and local proposal cache."""
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
from scripts.pack_native import READ_MODULES, zip_into
from scripts import pack_studio as source
from wassermark.meaning_editor import Editor
from wassermark.meaning_native import propose, prepare, safe_bank

def build(folder, dest):
    dest.mkdir(exist_ok=True, parents=True)
    for name in ['index.html','app.js','style.css','worker.js']:
        p=Path(__file__).with_name(name)
        if p.exists():
            shutil.copyfile(p,dest/name)
    shutil.copyfile(source.ROOT / source.PACKAGE /'studio/mark.svg',dest/'mark.svg')
    article=source.ROOT/'research/meaning_original191'
    text=(article/'input.txt').read_text()
    pools=propose(Editor(folder,threads=1),text)
    bank=safe_bank(text,prepare(text,(e for group in pools.values() for e in group)))
    print('options',len(bank),flush=True)
    doc={'text':text, 'edits':[asdict(e) for e in bank]}
    (dest/'article.json').write_text(json.dumps(doc,ensure_ascii=False))
    modules=set(READ_MODULES)|{'meaning_native','meaning_boundary','meaning_care','meaning_pressure','meaning_reviewcost','meaning_syntax'}
    assets={k[4:]:v for k,v in source.entries().items() if k.startswith(source.PACKAGE) and
            (k.endswith('.json') or (k.endswith('.py') and Path(k).stem in modules))}
    assets['demo.py']=Path(__file__).with_name('demo.py').read_bytes()
    (dest/'codec.zip').write_bytes(zip_into(assets))

if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
