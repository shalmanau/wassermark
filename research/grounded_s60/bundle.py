"""Generate allow-listed kernel specs without credentials, local caches or outputs."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).parent
EXTRA=[
    "src/wassermark/"+s+".py" for s in (
        "live_ar","pivot_sampling","lexical_pivot","local_certificate",
        "word_heads","word_tracks","word_track_race")
]+[
    "research/"+s+".py" for s in (
        "trace_s49/gpu","trace_s49/cpu","trace_s49/audit","trace_s49/blind","trace_s49/steps",
        "live_trial_s55/generate","live_trial_s55/workload","word_boundary/workload",
        "word_boundary_en/workload","grounded_s60/items")
]


def configuration(profile,stage,subset):
    if (profile not in ("ar4","paired") or stage not in ("gate","compare") or
            not set(subset.split(","))<=({"en","ru"} if profile=="ar4" else {"ar","fast"})):
        raise ValueError('incompatible request')
    conf=json.loads((HERE.parent/"trace_s49"/(profile+".json")).read_text())
    conf['entry']="research/grounded_s60/gpu.py"
    conf['files']+=EXTRA
    inp=HERE/(stage+".jsonl")
    digest=hashlib.sha256(inp.read_bytes()).hexdigest()
    conf['args']=['/kaggle/temp/wassermark/'+inp.name, '/kaggle/temp/models',
                  '/kaggle/working/profile',digest,profile,stage,subset]
    return conf


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=("ar4","paired"))
    p.add_argument("stage", choices=("gate","compare"))
    p.add_argument("subset")
    args=p.parse_args()
    conf=configuration(args.profile,args.stage,args.subset)
    (HERE/(args.profile+"_"+args.stage+".json")).write_text(json.dumps(conf,indent=2)+"\n")
