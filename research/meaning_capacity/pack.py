"""Private, reproducible corpus job. Only the indexed public sample may pass."""
import hashlib
from pathlib import Path
import sys
import json
from scripts.pack_kernel import build

FOLDER=Path(__file__).parent
GRAPH='a4ffa361ded38379b55b2e8f108817fe3291169000f635bbadb1a8c401e95972'


def package(w,dest,account):
    source=w/'capacity.json'
    graph=w/'graph.json'
    assert hashlib.sha256(graph.read_bytes()).hexdigest()==GRAPH
    rows=json.loads(source.read_text())
    indexed=json.loads((FOLDER/'index.json').read_text())
    assert len(rows)==len(indexed)==240
    for r,check in zip(rows,indexed,strict=True):
        assert hashlib.sha256(r.pop('text').encode()).hexdigest()==check['sha256'] and r==check
    names=('editor','text','syntax','mentions','constructions','subject','frame','models','permute')
    build(dest,account,'wassermark-prose-capacity','research/meaning_capacity/measure.py',
          [f'src/wassermark/meaning_{name}.py' for name in names]+[
              'research/meaning_capacity/models.json','research/meaning_gate/run.py',
              'research/meaning_gate/models.json','research/meaning_large/pilot.py',
              'research/meaning_large/model.json'],[],
          deps=['ufal.udpipe==1.4.0.1','pymorphy3==2.0.6','pymorphy3-dicts-ru==2.4.417150.4580142',
                'transformers==4.57.6','sentencepiece>=0.2'],
          data={'articles.json':source,'graph.json':graph},sources=[account+'/wassermark-local-order'])


if __name__=='__main__':package(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
