"""Rebuild the S84 pilot corpus using the frozen Wikinews snapshot from S75."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request

URL = ("https://huggingface.co/datasets/Fumika/Wikinews-multilingual/resolve/"
       "a77f72fe12cdba09b1d5819876520671706a1529/en_and_linked_multilingual_wikinews-v1.jsonl")
SHA = "b03da8d71ada96779e860e29a523a7e9f8bf5de3b595b45fd3c12d53b81958fa"
S75 = {1903, 1915, 2458, 3604, 3613, 14505}
STOP = re.compile(r'''[.?!…]["»”’']?(?=\s+["«“'‘(]?[А-ЯЁA-Z0-9]|$)''')
ABBR = re.compile(r"\b(?:[A-ZА-ЯЁ]|Mr|Mrs|Ms|Dr|St|Gen|Sen|Rep|Prof|г|ул|им|млн|млрд|тыс)\.$")
BAD = re.compile(r"^\s*(?:[-*#•|]|\d+\)\s)|https?://|\[\[|\{\{|www\.", re.M)


def split(blocks):
    text = "\n".join(b.strip() for b in blocks if b.strip())
    if BAD.search(text):
        return []
    start, chunks = 0, []
    for m in STOP.finditer(text):
        chunk = text[start:m.end()].strip()
        if m.end() < len(text) and ABBR.search(chunk):
            continue
        if "\n" in chunk or not 4 <= len(chunk.split()) <= 65:
            return []
        chunks.append(chunk)
        start = m.end()
    return chunks if start == len(text) else []


def select(path):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SHA:
            raise ValueError("Unexpected Wikinews revision")
    groups = {"ru": [], "en": []}
    seen = set()
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            lang = r["lang"]
            if lang not in groups or len(groups[lang]) == 12 or i in S75:
                continue
            sentences = split(r["text"])
            if not 16 <= len(sentences) <= 32 or r["url"] in seen or tuple(sentences) in seen:
                continue
            groups[lang].append(dict(id=f"{lang}-{i}",lang=lang,title=r["title"],
                                     url=r["url"],sentences=sentences))
            seen.update([r["url"],tuple(sentences)])
    if any(len(group) != 12 for group in groups.values()):
        raise ValueError({lang:len(items) for lang, items in groups.items()})
    return groups["ru"] + groups["en"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--source", type=Path)
    args = cli.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    source = args.source or args.output.with_name("wikinews.jsonl")
    if not source.exists():
        with urllib.request.urlopen(URL, timeout=100) as r:
            data = r.read(46_000_000)
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Download differs from snapshot")
        source.write_bytes(data)
    corpus = select(source)
    raw = json.dumps(corpus, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    args.output.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest())
