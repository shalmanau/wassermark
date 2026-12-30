"""Export the frozen data-derived token filter. No replacements are specified."""
import json
from pathlib import Path
import sys
import pymorphy3
from .anchors import get_masks


def export(w,path):
    seed=dict(get_masks(w))['1']['words']
    parser=pymorphy3.MorphAnalyzer()
    vocab=[]
    for word in seed:
        best=parser.parse(word)[0]
        if best.tag.grammemes & {'Name','Surn','Patr','Geox','Orgn','Trad'}:continue
        vocab.append(word)
    print(len(vocab))
    path.write_text(json.dumps(sorted(vocab),ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':export(*map(Path,sys.argv[1:]))
