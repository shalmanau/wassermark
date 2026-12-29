"""One condition-masked reviewer per question, excluding the previous two."""
import json
from pathlib import Path
import sys
import numpy as np
from research.stop_sentence.blind import collect, QUESTIONS, write_once, REVIEW

HERE = Path(__file__).parent
ASSIGN = dict(coord=(1,2,3,8),methods=(4,5,6,10),diffusion=(7,9,11,12))


def packets():
    corpus = collect()
    rows = json.loads((HERE / "results.json").read_bytes())["rows"]
    assert sorted(q for block in ASSIGN.values() for q in block) == list(range(1,13))
    for role, questions in ASSIGN.items():
        for q in questions:
            assert q not in REVIEW[role]
            seen = {}
            for r in rows:
                if r["question"] != q:
                    continue
                m = r["model"]
                s = corpus[q,m,"tracks"]["text"]
                for state,field in (("before","base_end"),("after","end")):
                    seen.setdefault(s[:r[field]], []).append((m,state))
            order = np.random.default_rng([927173,q]).permutation(len(seen))
            yield role,q,[list(seen.items())[i] for i in order]


if __name__ == "__main__":
    total = 0
    for role,q,items in packets():
        folder = Path(sys.argv[1]) / role
        folder.mkdir(parents=True,exist_ok=True)
        write_once(folder/"RUBRIC.md",(HERE/"RUBRIC.md").read_text())
        lines = [QUESTIONS[q-1]] + [f"{i}. {item[0]}" for i,item in enumerate(items,1)]
        write_once(folder/f"{q:02}.txt","\n\n".join(lines)+"\n")
        total += len(items)
        print(role,q,len(items))
    assert total == 40
