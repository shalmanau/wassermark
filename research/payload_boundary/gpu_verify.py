"""Verify published single-token failure witnesses, deletions and coverage."""
from collections import Counter
import json
from pathlib import Path
import sys

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.gpu_audit import rows
from research.payload_boundary.negative import HERE
from research.payload_boundary.reader import ALPHAS, layout, secret
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words


def verify(vocab):
    tok = vocabulary(vocab)
    raw = rows()
    audit = json.loads((HERE/"gpu_audit.json").read_bytes())
    proof = json.loads((HERE/"gpu_single.json").read_bytes())
    extra = json.loads((HERE/"gpu_extended.json").read_bytes())
    for i, record in extra.items():
        if i not in proof or any(x["reason"] != "inconclusive" for x in proof[i]["status"].values()):
            raise ValueError("additional run must address an unresolved case")
        if record["check"]["index"] != int(i):
            raise ValueError("incorrect additional case")
        proof[i] = record
    cases = {}
    print("BPE",Counter(d["natural_width"] for d in audit))
    for a in map(str,ALPHAS):
        counts = Counter()
        for i,(r,d) in enumerate(zip(raw,audit,strict=True)):
            if (i,r.question,r.bits)!=(d["index"],d["q"],d["bits"]):
                raise ValueError("answer order")
            if d["initial"][a]!="+":
                counts["original"]+=1
                continue
            s = d["deletions"][a]
            if len(s)!=d["n"]:
                raise ValueError("missing deletion")
            counts["delete_cases"]+=len(s)
            counts["delete_kept"]+=s.count("+")
            if s=="+"*len(s):
                counts["all_delete_"+r.arm]+=1
                counts["all_quality"]+=int(d["strict"])
            row = proof.get(str(i))
            if row is None:
                counts["pending"]+=1
                continue
            if "check" in row and row["check"]["index"]!=i:
                raise ValueError("case mismatch")
            label = row["status"][a]
            counts[label["reason"]]+=1
            if label["reason"]=="certified":
                if not row["check"]["passed"][a] or row["check"]["cases"]!=18488+(d["n"]-1)*26816:
                    raise ValueError("incomplete certificate")
                counts["covered_edits"]+=int(d["natural_width"]==1)
            elif label["reason"] in ("refused","incorrect"):
                raw_words = words(r.text)
                k,w = label["position"],label["word"]
                if raw_words[k]==w or len(tok.encode(("" if k==0 else " ")+w,add_special_tokens=False).ids)!=1:
                    raise ValueError("witness must be a one-token change")
                raw_words[k]=w
                x = " ".join(raw_words)
                y = layout(tok,x)
                if int((y.head.cumsum()==k).sum())!=1:
                    raise ValueError("word boundaries changed")
                h = BoundaryPayload(tok,secret(r.key))
                z = h.detect(x,alpha=float(a))
                if z.detected!=(label["reason"]=="incorrect") or (
                        z.detected and z.bits==r.bits and z.value==r.value):
                    raise ValueError("witness failed to reproduce")
                cases[i,a]=z.p
        print(a,dict(counts))
    print("witness p",cases)


if __name__=="__main__":
    verify(Path(sys.argv[1]))
