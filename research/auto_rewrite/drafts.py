"""S24. Freeze natural drafts; keep all material, including weak source answers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from wassermark.sentence_payload import BOUNDARY,segments
from wassermark.wordcode import words


HERE = Path(__file__).parent
FILES = {
    "ar":"dc393ae5781ea4c80feb476203a8df092d810ed664d8d6032e768869505aaeaa",
    "fast":"3ef9018434d50f3d4b5321d2b573abd43fe51f0c5c64d82df86f289af6d7130e",
}
CLOSE = re.compile(f"(?:{BOUNDARY.pattern})+")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",
                          encoding="utf-8")


def fingerprint(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def spans(text):
    """Preserve material outside editable fragments instead of eliding it."""
    records = []
    pos = 0
    for m in list(CLOSE.finditer(text))+[None]:
        end = m.start() if m else len(text)
        if words(text[pos:end]):
            a = pos+len(text[pos:end])-len(text[pos:end].lstrip())
            b = end-len(text[pos:end])+len(text[pos:end].rstrip())
            records.append(dict(start=a,stop=b,body=text[a:b],terminator=m[0] if m else ""))
        pos = m.end() if m else end
    assert tuple(words(x["body"]) for x in records)==segments(text)
    return records


def render(row,chosen):
    cursor,chunks = 0,[]
    for seg,version in zip(row["slots"],chosen,strict=True):
        chunks.extend([row["text"][cursor:seg["start"]],version])
        cursor = seg["stop"]
    text = "".join(chunks)+row["text"][cursor:]
    if segments(text)!=tuple(words(x) for x in chosen):
        raise ValueError("editor changed the segmentation")
    return text


def collect(folder):
    result = []
    for model,digest in FILES.items():
        path = folder/f"{model}.jsonl"
        if fingerprint(path)!=digest:
            raise ValueError(f"{path} differs from the predeclared source")
        values = [json.loads(s) for s in path.read_text().splitlines()]
        plain = [row for row in values if row["arm"]=="plain"]
        assert len(plain)==6
        for j,row in enumerate(plain):
            text = row["text"]
            slots = spans(text)
            item = dict(id=len(result),model=model,index=j,source=row["source"],
                        text=text,slots=slots,stage="pilot" if j<2 else "rest")
            assert render(item,[s["body"] for s in slots])==text
            result.append(item)
    assert [r["source"] for r in result[:6]]==[r["source"] for r in result[6:]]
    return result
