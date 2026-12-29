"""Replay both independent S61 ballots, including refusals and tied winners."""
import hashlib
import json
from research.counterfactual_s61.analysis import HERE, capacity, order, review, summary, verify


def test_replays():
    rows=verify(HERE/"candidates.json")
    data=json.loads((HERE/"capacity.json").read_bytes())
    assert data["sha"]==hashlib.sha256((HERE/"candidates.json").read_bytes()).hexdigest()
    for doc,ref in data["capacity"].items():
        assert capacity([r for r in rows if str(r["doc"])==doc])==ref
    votes=json.loads((HERE/"reviews.json").read_bytes())
    out=summary(rows,votes)
    assert out==json.loads((HERE/"quality.json").read_bytes())
    assert not out["quality_gate"]
    assert out["groups"]["positive"]["coverage"]==26
    assert out["groups"]["reverse"]["pass_both"]==12
    assert out["groups"]["positive"]["pass_both"]==5


def test_frozen_winners(tmp_path):
    rows=verify(HERE/"candidates.json")
    for idx,ballot in json.loads((HERE/"reviews.json").read_bytes()).items():
        reviewer=int(idx)
        assert review(rows,tmp_path,reviewer,False)==68
        keys=order(rows,reviewer)
        assert {f"{i}-{j}" for i,j in keys}==ballot["marks"].keys()
        lines=[]
        for k,(i,j) in enumerate(keys,1):
            vote=ballot["marks"][f"{i}-{j}"]
            lines.append(f"{k} {vote['grade']} {vote['reason']}".rstrip())
        (tmp_path/idx/"grades.txt").write_text("\n".join(lines)+"\n")
        assert review(rows,tmp_path,reviewer,True)["marks"]==ballot["marks"]
