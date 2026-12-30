"""Allowlist for a private CPU run. Only the indexed public snapshot can pass."""
import hashlib
from pathlib import Path
import sys
import json
from scripts.pack_kernel import build


def main(dest,source,user):
    rows=json.loads(source.read_text())
    indexed=json.loads(Path('research/meaning_multiview/index.json').read_text())
    assert len(rows)==len(indexed)
    for r,check in zip(rows,indexed,strict=True):
        assert hashlib.sha256(r.pop('text').encode()).hexdigest()==check['sha256'] and r==check
    names=('editor','text','syntax','mentions','constructions','subject','frame')
    build(dest,user,'wassermark-view-grammar','research/meaning_length/kaggle.py',
          [f'src/wassermark/meaning_{name}.py' for name in names],[],
          deps=['ufal.udpipe==1.4.0.1','pymorphy3==2.0.6','pymorphy3-dicts-ru==2.4.417150.4580142'],
          data={'articles.json':source},cpu=True)


if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
