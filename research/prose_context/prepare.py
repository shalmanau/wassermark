"""P1 preparation. Input/output texts and caches stay outside the repository."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata
import xml.etree.ElementTree as ET

from wassermark.encoders import OPUS_DE, Translator

XML_URL = ("https://raw.githubusercontent.com/wmt-conference/wmt23-news-systems/"
           "460aa1ca168816b6438e38d3c4ee6026099a4db4/xml/wmttest2023.ru-en.all.xml")
XML_SHA = "b165765773c54d96046c8a2e7f28232027a2351ed6fe79f3447efc34f7c1fb51"
OPUS_WEIGHTS = "da068344b1b0c20e6d4a8f77f48e06646b90d679029006b18579e68977206bdd"
SYSTEMS = ("GPT4-5shot", "NLLB_Greedy", "ONLINE-B", "ONLINE-W")
SELECTED = (("aif.143903", 0), ("altapress.ru.37320", 1), ("belta.by.76941", 1),
            ("eg-online.ru.3504", 1), ("euronews-ru.32393", 1), ("gazeta.ru.34404", 2),
            ("infox.ru.36084", 0), ("infox.ru.36099", 1))
N = 12


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def fetch_xml(directory: Path):
    import requests

    path = directory / "ru_en_all.xml"
    if path.exists():
        if digest(path) != XML_SHA:
            raise ValueError(f"Refusing to overwrite an unexpected file {path}")
        return path
    r = requests.get(XML_URL, timeout=(15, 60))
    r.raise_for_status()
    if hashlib.sha256(r.content).hexdigest() != XML_SHA:
        raise ValueError("Unexpected XML file")
    path.write_bytes(r.content)
    return path


def normal(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def checked_rows(document, path, ids):
    segments = document.findall(path + "/p/seg")
    if [s.attrib["id"] for s in segments] != ids or len(set(ids)) != len(ids):
        raise ValueError(f"Segment IDs differ in {document.attrib['id']} {path}")
    return [" ".join("".join(s.itertext()).split()) for s in segments]


def read_news(xml: Path):
    """Choose uninterrupted windows by RU source only, then attach translations."""
    if digest(xml) != XML_SHA:
        raise ValueError("XML hash mismatch")
    root = ET.parse(xml)
    docs = root.findall(".//doc[@domain='news']")
    selected = []
    for doc in docs:
        source = doc.findall("src/p/seg")
        valid = [bool(re.search(r'[.!?][»”"]?$', (s.text or "").strip())) for s in source]
        start = next((i for i in range(len(source) - N + 1) if all(valid[i:i+N])), None)
        if start is not None:
            selected.append((doc, start))
    if (len(docs), len(selected)) != (54, 22):
        raise ValueError("Unexpected number of eligible documents")
    chosen = selected[:len(SELECTED)]
    if tuple((a.attrib["id"], i) for a, i in chosen) != SELECTED:
        raise ValueError("Predeclared article windows differ")
    articles = []
    for doc, start in chosen:
        if doc.attrib["origlang"] != "ru" or doc.attrib["domain"] != "news":
            raise ValueError("Only originally Russian news is eligible")
        ids = [s.attrib["id"] for s in doc.findall("src/p/seg")]
        window = slice(start, start + N)
        source = checked_rows(doc, "src", ids)[window]
        ref = checked_rows(doc, "ref[@translator='refA']", ids)[window]
        systems = [checked_rows(doc, f"hyp[@system='{name}']", ids)[window] for name in SYSTEMS]
        en = [list(row) for row in zip(*systems, strict=True)]
        if any(not text for row in [source, ref, *en] for text in row):
            raise ValueError(f"Empty version in {doc.attrib['id']}")
        para = [i for i, p in enumerate(doc.findall("src/p")) for _ in p.findall("seg")][window]
        articles.append(dict(id=doc.attrib["id"], start=start, ids=ids[window],
                             para=para, src=source, ref=ref, en=en))
    return articles


def duplicates(articles):
    cross = defaultdict(set)
    unique = defaultdict(Counter)
    for a in articles:
        for i in range(len(a["ids"])):
            groups = {"src": [a["src"][i]], "ref": [a["ref"][i]], "en": a["en"][i]}
            if "de" in a:
                groups["de"] = a["de"][i]
            for name, row in groups.items():
                values = {normal(t) for t in row}
                unique[name][len(values)] += 1
                for text in values:
                    cross[text].add((a["id"], i))
    return dict(across_articles=sum(len({a for a, i in ids}) > 1 for ids in cross.values()),
                across_source_segments=sum(len(ids) > 1 for ids in cross.values()),
                unique_in_position={name: dict(sorted(c.items())) for name, c in unique.items()})


def german(articles, model: Path, cache: Path):
    en = list(dict.fromkeys(t for a in articles for row in a["en"] for t in row))
    en.sort(key=len)
    if len(en) > len(SELECTED) * N * len(SYSTEMS):
        raise ValueError("Candidate budget")
    if digest(model / "pytorch_model.bin") != OPUS_WEIGHTS:
        raise ValueError("Unexpected Marian weights")
    header = dict(source=XML_SHA, mt=OPUS_DE[1], systems=list(SYSTEMS), batch=24, max_new=96)
    header["inputs_sha256"] = hashlib.sha256(json.dumps(en, ensure_ascii=False).encode()).hexdigest()
    state = json.loads(cache.read_text()) if cache.exists() else dict(header=header, outputs=[],
            cpu_s=0.0, wall_s=0.0, input_truncated=0, output_near_limit=0)
    if state["header"] != header:
        raise ValueError("Translation cache does not match the fixed inputs")
    start = len(state["outputs"])
    if start > len(en) or (start != len(en) and start % 24):
        raise ValueError("Incomplete translation batch")
    if start < len(en):
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        mt = Translator(model)
        for pos in range(start, len(en), 24):
            batch = en[pos:pos+24]
            t = time.process_time()
            w = time.perf_counter()
            texts = mt.translate(batch, batch_size=24, beams=1, max_new_tokens=96)
            state["wall_s"] += time.perf_counter() - w
            state["cpu_s"] += time.process_time() - t
            state["input_truncated"] += sum(len(ids) > 256 for ids in mt.tokenizer(batch).input_ids)
            targets = mt.tokenizer(text_target=texts).input_ids
            state["output_near_limit"] += sum(len(ids) >= 96 for ids in targets)
            state["outputs"].extend(" ".join(t.split()) for t in texts)
            write_json(cache, state)
            print(f"Translated {len(state['outputs'])}/{len(en)} unique sentences, "
                  f"{state['cpu_s']:.1f} CPU s", flush=True)
    by_text = dict(zip(en, state["outputs"], strict=True))
    for a in articles:
        a["de"] = [[by_text[text] for text in row] for row in a["en"]]
    state["empty"] = sum(not text for text in state["outputs"])
    state["unique_inputs"] = len(en)
    state["unique_outputs"] = len(set(state["outputs"]))
    if state["empty"]:
        raise ValueError(f"{state['empty']} empty translations, stop before scoring")
    return {k: v for k, v in state.items() if k != "outputs"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    articles = read_news(fetch_xml(args.directory))
    print("Source checks", duplicates(articles), flush=True)
    stats = german(articles, args.model, args.directory / "translation.json")
    write_json(args.directory / "articles.json", articles)
    manifest = dict(xml_sha256=XML_SHA, articles_sha256=digest(args.directory / "articles.json"),
                    windows=SELECTED, ids=[a["ids"] for a in articles],
                    paragraphs=[len(set(a["para"])) for a in articles],
                    mt=stats, duplicates=duplicates(articles))
    write_json(args.directory / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
