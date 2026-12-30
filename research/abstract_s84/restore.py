"""Rebuild local transform dictionaries using articles as the identity check."""
import hashlib
import json
from pathlib import Path
import sys
from .stats import load


def restore(folder):
    docs=json.loads((folder/'corpus.json').read_text())
    for lang in ('ru','en'):
        for task in ('mt','rephrase'):
            name=f'{lang}-{task}.json'
            src=load(name)
            out={s:src[hashlib.sha256(s.encode()).hexdigest()] for d in docs
                 if d['lang']==lang for s in d['sentences']}
            if len(src)!=len(out):
                raise ValueError('Corpus mismatch')
            (folder/name).write_text(json.dumps(out,ensure_ascii=False,indent=2))


if __name__=='__main__':
    restore(Path(sys.argv[1]))
