"""Recalculate the *same* controls with a different, fixed detection rule."""
import argparse
import json
from pathlib import Path
import numpy as np
from research.word_calibration.compute import compute, GROUPS, HERE as S34
from research.word_calibration.report import statistics
from .workload import HERE


def save(source=None):
    if source:
        if (S34/'data.json').read_bytes()!=(source/'data.json').read_bytes():
            raise ValueError('Different controls')
        arrays={g:np.load(source/(g+'.npy'),allow_pickle=False) for g in GROUPS}
        np.savez_compressed(HERE/"scores.npz",**arrays)
    with np.load(HERE/"scores.npz",allow_pickle=False) as data:
        stats=statistics({g:data[g] for g in GROUPS})
    (HERE/"calibration.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in stats["summary"].items() if k.startswith("alerts")})
    print([(a['key'],a['group'],a["raw"]["k"],a["all"]["k"]) for a in stats["records"] if a["level"]==.01])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path)
    p.add_argument("--compute",nargs=2,metavar=("TOKENIZER","GROUP"))
    args=p.parse_args()
    if args.compute:
        tok,g=args.compute
        assert g in GROUPS and not (args.source/(g+'.npy')).exists()
        compute(args.source,tok,g,mode="rim1")
    else:
        save(args.source)
