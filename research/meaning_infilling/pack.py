from scripts.pack_kernel import build
from pathlib import Path
import sys

if __name__=='__main__':
    dest,account=sys.argv[1:3]
    folder='research/meaning_infilling/'
    files=['research/meaning_ranking/'+v for v in ['train.py','net.py','noise.py','model.json']]
    files.extend([folder+v for v in ['model.json','spans.py']])
    build(Path(dest),account,'wassermark-learned-span',folder+'train.py',
          files,[],deps=['transformers==4.57.6','sentencepiece>=0.2'])
