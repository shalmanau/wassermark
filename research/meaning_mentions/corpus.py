"""Fixed-order excerpts of public Wikimedia snapshots, never consumed by the editor."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import re
import time

import requests

REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
URL = "https://datasets-server.huggingface.co/rows"
WORD = re.compile(r"[^\W_]+(?:\u0301[^\W_]*)*")
TITLE = {
    "ru": re.compile(r"[А-ЯЁ][а-яё]{1,}, [А-ЯЁ][а-яё]{1,}(?: [А-ЯЁ][а-яё]{1,})?"),
    "en": re.compile(r"[A-Z][a-z]+(?: [A-Z][a-z]+){1,2}"),
}
BIBLIOGRAPHY = re.compile(
    r"references|sources|external links|further reading|bibliography|see also|notes|"
    r"publications|selected works|filmography|discography|literature|"
    r"примечания|ссылки|литература|список литературы|см\. также|источники|"
    r"библиография|фильмография|публикации|основные работы|сочинения|дискография",
    re.I,
)


def paragraph_text(source):
    kept = []
    for line in source.splitlines():
        p = ' '.join(line.split())
        if BIBLIOGRAPHY.fullmatch(p):
            break
        if (len(WORD.findall(p)) < 6 or not re.search(r'[.!?…][»”"\')]*$', p)
                or re.match(r"[-—*•:|]|\d+\.\s", p) or re.search(r"https?://|\{\{", p)):
            continue
        kept.append(p)
    text = '\n\n'.join(kept)
    words = list(WORD.finditer(text))
    if len(words) > 700:
        # Keep the longest prefix ending in a complete sentence under 700 words.
        stops = list(re.finditer(r'[.!?…][»”"\')]*(?=\s+|$)', text[:words[700].start()]))
        if not stops:
            return ""
        text = text[:stops[-1].end()]
    return text if len(WORD.findall(text)) >= 250 else ""


def example(lang, data):
    if data["truncated_cells"]:
        return None
    row = data["row"]
    title = row["title"]
    if not TITLE[lang].fullmatch(title):
        return None
    lead = row["text"][:200].replace("\u0301", "")
    if (not set(WORD.findall(title)) <= set(WORD.findall(lead))
            or not re.search(r"\b[12]\d{3}\b", lead)):
        return None
    if lang == "en" and not re.search(r"\b(?:born|died)\b|\d{4}\s*[–−—-].*?\d{4}", lead, re.I):
        return None
    text = paragraph_text(row["text"])
    if not text:
        return None
    return dict(lang=lang, index=data["row_idx"], title=title, url=row["url"],
                article_id=row["id"], words=len(WORD.findall(text)),
                sha256=sha256(text.encode()).hexdigest(), text=text)


def page(lang, offset):
    params = dict(dataset="wikimedia/wikipedia", config="20231101."+lang,
                  split="train", offset=offset, length=50)
    for attempt in range(3):
        try:
            response = requests.get(URL, params=params, timeout=30)
            response.raise_for_status()
            if response.headers.get("X-Revision") != REVISION:
                raise ValueError("unexpected snapshot revision")
            rows = response.json()["rows"]
            if [r["row_idx"] for r in rows] != list(range(offset, offset+50)):
                raise ValueError("unexpected snapshot row order")
            return rows
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def collect(lang):
    selected = []
    for i in range(100000, 101200, 50):
        for row in page(lang, i):
            if (doc := example(lang, row)):
                doc["part"] = "dev" if len(selected) < 6 else "test"
                selected.append(doc)
                if len(selected) == 12:
                    return selected
        print(lang, i+50, len(selected), flush=True)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("articles", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    docs = collect("ru") + collect("en")
    metadata = dict(revision=REVISION, articles=[{k: v for k, v in d.items() if k != "text"}
                                              for d in docs])
    if args.manifest.exists() and json.loads(args.manifest.read_text()) != metadata:
        raise ValueError("article subset changed")
    args.manifest.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    args.articles.write_text(json.dumps(docs, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
