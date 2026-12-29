"""Reproduce the 36 message-bearing S29-E quartets with rounded map coordinates."""
from pathlib import Path
import json
import sys

from research.geo_editor.tasks import INSTR, cases
from research.rewriter4.tasks import pack
from wassermark import geo_coordinates as g

HERE=Path(__file__).parent


def design():
    profiles=json.loads((HERE/'cheap.json').read_bytes())
    base=[r for r in cases() if r['marked'] and not r['wide']]
    assert len(base)==36
    return [(p,r) for p in ("I","A") if profiles[p]["eligible"] for r in base]


def rows():
    instruction,limit=INSTR['to_ru']
    return [dict(id=i,input=g.render(case["ids"],profile),instruction=instruction,limit=limit)
            for i,(profile,case) in enumerate(design())]


if __name__=="__main__":
    from research.rewriter4.gpu import prepare,tokenizer_from
    tasks=rows()
    batches=prepare(tasks,tokenizer_from(Path(sys.argv[1])))
    digest=pack(tasks,folder=HERE,filename='gpu',out='geo-coordinates')
    print("n",len(tasks),"unique inputs",len(set(t['input'] for t in tasks)),
          "batches",len(batches),"max input",max(b[-1][1] for b in batches),digest)
