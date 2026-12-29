"""S65 on authorized fictional examples only."""
from __future__ import annotations

import json
from pathlib import Path

from wassermark.wordcode import words
from .engine import evaluate
from .patches import sentences, versions, automatic, manual

HERE = Path(__file__).parent


def read(name):
    return json.loads((HERE/name).read_text())


def save(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


def inputs():
    source = read("source.json")
    suggestions = read("editor.json")
    for item in source:
        idx = item["id"]
        text = item["text"]
        sequence = sentences(text)
        assert "".join(sequence) == text
        assert len(sequence) == len(suggestions[str(idx)])
        edits = [manual(s,p) for s,p in zip(sequence,suggestions[str(idx)],strict=True)]
        yield idx, text, sequence, edits


def run():
    output = []
    for idx,text,sequence,editor in inputs():
        auto = [automatic(s) for s in sequence]
        n = len(words(text))
        for arm,edits in (("auto",auto),("editor",editor)):
            rows = [versions(s,p) for s,p in zip(sequence,edits,strict=True)]
            restricted = [[v for v in row if len(v.changes)<=1] for row in rows]
            item = {"id":idx,"arm":arm,"words":n,"patches":[len(p) for p in edits]}
            item["all"] = evaluate(rows,n//4,n//8)
            item["single"] = evaluate(restricted,n//4,n//8,full=False)
            output.append(item)
            print(idx,arm,item["all"]["formal"],item["all"]["examined"],flush=True)
    save(HERE/"results.json",output)


if __name__ == "__main__":
    run()
