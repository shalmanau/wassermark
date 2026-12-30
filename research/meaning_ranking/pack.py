from scripts.pack_kernel import build
from pathlib import Path
import sys

if __name__=='__main__':
    dest,spans,account=sys.argv[1:4]
    folder='research/meaning_ranking/'
    build(Path(dest),account,'wassermark-local-order',folder+'train.py',
          [folder+v for v in ['net.py','noise.py','model.json']],[],
          deps=['transformers==4.57.6'],data={'aligned.json':Path(spans)})
