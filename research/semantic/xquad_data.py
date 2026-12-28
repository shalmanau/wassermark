"""Preserve original SQuAD question order before attaching XQuAD translations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from time import process_time
import unicodedata

import numpy as np
import requests

from wassermark.minilm import MiniLM

REV = "7d30520c717524000f0d9d2f9c10a069acd9d285"
LANGUAGES = ("en", "ru", "de")
N = 12
SHA = {
    "dev-v1.1.json": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
    "xquad.en.json": "e4c57d1c9143aaa1c5d265ba5987a65f4e69528d2a98f29d6e75019b10344f29",
    "xquad.ru.json": "208d5b1aa154c52b1b5c5eda16281e455e8fd198cdb9af3f469f0d6037d973bf",
    "xquad.de.json": "990b5d746746ed65ed4702ea5f35f99ffa4e2f1c390c07d003642acd937916f9",
}


def source(root: Path, name: str):
    url = ("https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
           if name == "dev-v1.1.json" else
           f"https://raw.githubusercontent.com/google-deepmind/xquad/{REV}/{name}")
    root.mkdir(exist_ok=True, parents=True)
    file = root / name
    if file.exists():
        content = file.read_bytes()
    else:
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        content = response.content
    if hashlib.sha256(content).hexdigest() != SHA[name]:
        raise ValueError(f"{name} checksum mismatch")
    if not file.exists():
        file.write_bytes(content)
    return json.loads(content)["data"]


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def aligned(data):
    ids, cards = [], {}
    for article, item in enumerate(data):
        for para, document in enumerate(item["paragraphs"]):
            context = document["context"]
            for row in document["qas"]:
                qid = row["id"]
                if qid in cards:
                    raise ValueError("duplicate ID")
                answer = next((a["text"] for a in row["answers"]
                               if a["text"].strip() and a["text"] in context), None)
                if answer is None or not row["question"].strip():
                    raise ValueError("question or answer is missing")
                ids.append((article, para, qid))
                cards[qid] = (row["question"], context, answer)
    return ids, cards


def inventory(root):
    # No translation-dependent choice, including the handling of duplicates.
    original = source(root, "dev-v1.1.json")
    en = source(root, "xquad.en.json")
    ids, cards = aligned(en)
    if len(en) != 48 or len(ids) != 1190:
        raise ValueError("unexpected XQuAD structure")
    order = [[q["id"] for p in a["paragraphs"] for q in p["qas"]] for a in original]
    original_ids = [item for row in order for item in row]
    if len(original_ids) != 10_570 or len(set(original_ids)) != 10_570:
        raise ValueError("unexpected original corpus")
    article = {item: i for i, row in enumerate(order) for item in row}
    selected = {}
    seen = set()
    for i in range(len(en)):
        actual = [qid for a, _, qid in ids if a == i]
        title_id = article[actual[0]]
        expected = [qid for qid in order[title_id] if qid in cards]
        if title_id in seen or expected != actual:
            raise ValueError("source order differs from SQuAD")
        seen.add(title_id)
        if len(expected) >= N:
            selected[i] = expected[:N]
    if len(selected) != 47 or len(seen) != 48:
        raise ValueError("incorrect article selection")
    fixed_ids = [qid for row in selected.values() for qid in row]
    assert len(set(fixed_ids)) == len(fixed_ids) == 564
    report = {
        "sha256": SHA, "same_order_as_squad_articles": len(seen), "xquad_ids": len(ids),
        "eligible_articles": list(selected), "selected_ids": len(fixed_ids),
        "selected_sha256": hashlib.sha256("\n".join(fixed_ids).encode()).hexdigest(),
        "question_duplicates_by_article": {}, "parallel_triplets": {},
    }
    texts = {}
    for lang in LANGUAGES:
        pairs, translated = aligned(source(root, f"xquad.{lang}.json"))
        if pairs != ids:
            raise ValueError(f"{lang}: different IDs or paragraph assignments")
        report["parallel_triplets"][lang] = len(pairs)
        questions = {i: [translated[qid][0] for qid in group] for i, group in selected.items()}
        report["question_duplicates_by_article"][lang] = [
            i for i, row in questions.items() if len(set(map(normalized, row))) < len(row)
        ]
        texts[lang] = questions
    lengths = {
        i: [len(re.findall(r"[^\W_]+", normalized(q))) for q in row]
        for i, row in texts["en"].items()
    }
    return texts, lengths, report


def embeddings(root, model):
    texts, lengths, report = inventory(root)
    encoder = MiniLM(model)
    directory = root / "minilm-single-v1"
    directory.mkdir(exist_ok=True)
    result = {}
    report["embedding_sha256"] = {}
    report["cpu_ms_per_list_from_new_encodings"] = []
    for i in report["eligible_articles"]:
        path = directory / f"{i:02}.npy"
        if path.exists():
            x = np.load(path, allow_pickle=False)
        else:
            start = process_time()
            x = np.array([[encoder.encode(text) for text in texts[lang][i]] for lang in LANGUAGES])
            report["cpu_ms_per_list_from_new_encodings"].append(
                1000 * (process_time() - start) / len(LANGUAGES)
            )
            tmp = path.with_suffix(".partial.npy")
            np.save(tmp, x, allow_pickle=False)
            tmp.replace(path)
        if x.shape != (3, N, 384) or not np.allclose(np.linalg.norm(x, axis=2), 1.0, atol=1e-5):
            raise ValueError(f"invalid vectors in {path.name}")
        report["embedding_sha256"][str(i)] = hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()
        result[i] = x.astype(float)
        print("article", i, "encoded", flush=True)
    return result, lengths, report
