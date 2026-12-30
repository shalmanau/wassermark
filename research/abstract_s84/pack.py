"""Run from the repository root with a local corpus and an empty destination."""
from pathlib import Path
import sys
from scripts.pack_kernel import build

if __name__ == '__main__':
    account,work,dest = sys.argv[1:]
    build(Path(dest),account,'wassermark-summary-s84','research/abstract_s84/gpu.py',
          ['research/rewriting/'+p for p in ('generate.py','weights.json','weights.py')]
          +['src/wassermark/encoders.py'],[],data={'corpus.json': Path(work)/'corpus.json'},
          deps=['transformers==4.57.6','sentencepiece>=0.2'])
