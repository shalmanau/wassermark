"""Replace complete sentences for a public, reproducible demo. No key required."""
import argparse
import re
import sys
from research.rewriting.editorial import rewritten

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("indices",type=int,nargs="+",help="sentence numbers from 1 to 21")
    a=p.parse_args()
    pieces=re.split(r"(?<=[.!?…])\s+",sys.stdin.read().strip())
    other=rewritten()
    if len(pieces)!=len(other) or not all(1<=n<=len(pieces) for n in a.indices):
        p.error("expected the 21-sentence sky explanation and valid sentence numbers")
    for n in a.indices:
        pieces[n-1]=other[n-1]
    print(" ".join(pieces))
