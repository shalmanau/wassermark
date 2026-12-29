"""One fixed S30d Marian control on each of the S30-H inputs."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from research.bilingual_prose.prepare import translated
from .pilot import fixed_file,HERE,LANG
from .hy_tasks import exercises


def run(models):
    import torch

    torch.set_num_threads(1)
    rows=exercises()
    fixed_file(HERE/"hy_examples.json",rows)
    rows=[r for r in rows if r["issued"]]
    result={}
    for j,direction in enumerate(("en-ru","ru-en")):
        inputs=[r[LANG[j]] for r in rows]
        [outputs],info=translated([inputs],models/direction,direction)
        gc.collect()
        print(json.dumps(info,indent=2))
        result.update({str(2*r["id"]+j):text for r,text in zip(rows,outputs,strict=True)})
    fixed_file(HERE/"hy_marian.json",result)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models",type=Path)
    run(ap.parse_args().models)
