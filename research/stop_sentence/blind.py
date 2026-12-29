"""One fixed suffix trim. Only text and the public flag are used to choose the cut."""
import argparse
import json
from pathlib import Path
import re
import numpy as np

from research.word_boundary_en.workload import HERE as SOURCE, QUESTIONS

REVIEW = dict(diffusion=(1,2,3,10),coord=(4,5,6,7),methods=(8,9,11,12))
MODES = tuple((m,a) for m in ("ar","fast") for a in ("plain","tracks"))
END = re.compile(r"""[.?!]["'’”\]\)]*(?=\s|$)""")
SHORT = re.compile(r"(?i)(?:\b(?:e\.g|i\.e|etc|mr|mrs|dr|[a-z])\.|(?:^|\n)[ \t]*[0-9]+\.)$")


def trim(text, capped):
    if not capped:
        return text
    ends = [m.end() for m in END.finditer(text)
            if not SHORT.search(text[:m.start()+1])]
    return text[:ends[-1]] if ends else text


def perm(q):
    return [MODES[j] for j in np.random.default_rng([823471,q]).permutation(4)]


def collect():
    rows = json.loads((SOURCE/"answers.json").read_bytes())
    chosen = {(r["source"]+1,r["model"],r["arm"]):r for r in rows
              if r["arm"] in ("plain","tracks")}
    assert len(rows)==96 and len(chosen)==48
    return chosen


def write_once(path,data):
    if path.exists() and path.read_text()!=data:
        raise ValueError(f"Different packet {path}")
    path.write_text(data)


def make(dest):
    rows = collect()
    rubric = (SOURCE/"BLIND.md").read_text().replace("Три файла по восемь ответов", "Четыре файла по четыре ответа").replace("из восьми пар", "из четырёх пар")
    for marker,questions in REVIEW.items():
        path=dest/marker
        path.mkdir(parents=True,exist_ok=True)
        write_once(path/"RUBRIC.md",rubric)
        for q in questions:
            fragments=[QUESTIONS[q-1]]
            for j,(m,a) in enumerate(perm(q), start=1):
                row=rows[q,m,a]
                fragments.append(f"{j}. "+trim(row["text"],row["capped"]))
            write_once(path/f"{q:02}.txt","\n\n".join(fragments)+"\n")


def grades(dest):
    values={}
    for marker,questions in REVIEW.items():
        for q in questions:
            raw=(dest/marker/f"r{q:02}.txt").read_text().strip().split()
            if len(raw)!=4 or not all(re.fullmatch("[01]{2}",v) for v in raw):
                raise ValueError(f"Check {marker} {q}")
            for (m,a),v in zip(perm(q),raw,strict=True):
                values[q,m,a]=v
    assert len(values)==48
    return values


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("root",type=Path)
    args.add_argument("--check",action="store_true")
    opts=args.parse_args()
    if opts.check:
        print(len(grades(opts.root)))
    else:
        make(opts.root)
