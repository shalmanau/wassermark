"""Private, reproducible GPU training with a local public graph and pinned sources."""
from pathlib import Path
import sys
from scripts.pack_kernel import build

if __name__ == '__main__':
    dest, graph, account = sys.argv[1:4]
    build(Path(dest), account, 'wassermark-exchange-order',
          'research/meaning_exchange/train.py',
          ['research/meaning_exchange/pairs.py', 'research/meaning_ranking/net.py',
           'research/meaning_ranking/model.json', 'research/meaning_linearize/train.py']
          + ['src/wassermark/meaning_'+n+'.py' for n in
             ['models', 'graph', 'syntax', 'linearize', 'constructions', 'text', 'frame']],
          ['/kaggle/temp/wassermark/graph.json'],
          deps=['transformers==4.57.6', 'pymorphy3==2.0.6',
                'pymorphy3-dicts-ru==2.4.417150.4580142'],
          data={'graph.json': Path(graph)})
