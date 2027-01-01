"""Recompute the live sender on the documents whose candidate pool changes."""

import argparse
import json
from pathlib import Path
from research.holdout198.cache import documents, fetch
from research.holdout198.attacks import local
from research.holdout198.panels import fragments
from research.holdout198.study import messages, digest
from research.confirm211.study import status
from wassermark.meaning_native import safe_bank, prepare, preserve_speech
from wassermark.meaning_burst import receive
from wassermark.meaning_transport import write


def run(root, dest):
    archive = Path(__file__).parent.parent / "confirm211/results/articles.jsonl"
    old = {
        e["id"]: e["trials"]["release"]
        for l in archive.read_text().splitlines()
        if (e := json.loads(l))["n"] == 1000
    }
    changes = {
        v["id"]: v for v in json.loads((archive.parent / "edits.json").read_bytes())
    }
    out = []
    for i, did, n, text in documents(root / "test.jsonl", 80, 160, [1000]):
        raw, _ = fetch(root / "cache" / str(n) / (did + ".json"), text)
        bank = safe_bank(text, prepare(text, raw))
        reduced = preserve_speech(text, bank)
        before = old[did]
        if len(reduced) == len(bank):
            continue
        msg = messages(i, did, [None] * 160)["raw0"]
        q = write(text, msg, reduced, release=True)
        record = dict(
            id=did,
            removed=len(bank) - len(reduced),
            bank=len(bank),
            prior=before["clean"],
            prior_word=before.get("word"),
            prior_natural=before.get("natural"),
            prior_phrase=before.get("phrase"),
            current="refused",
            changed=bool(before.get("sha")),
            word=None,
        )
        if q:
            assert all(e in reduced for e in q.edits)
            assert status(receive(q.text), msg) == "ok"
            if did in changes:
                chosen = changes[did]
                phrase = next(t for t in fragments(text) if digest(t) == chosen["hash"])
                for key, name in (("word", "natural"), ("phrase", "phrase")):
                    a, b = chosen[key]
                    if not a or q.text.count(phrase) != 1:
                        record[name] = "missing"
                        continue
                    assert phrase.count(a) == 1
                    record[name] = status(
                        receive(q.text.replace(phrase, phrase.replace(a, b))), msg
                    )
            record.update(
                current="ok",
                sha=digest(q.text),
                changed=before.get("sha") != digest(q.text),
                word=status(receive(local(q.text, did)["word"]), msg),
            )
        out.append(record)
        print(
            did,
            len(bank) - len(reduced),
            record["prior"],
            record["current"],
            record["changed"],
            flush=True,
        )
    dest.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    run(**vars(p.parse_args()))
