"""Reproduce the S99 pilot on the local biography excerpts. No reader-side corpus."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from wassermark import meaning_mentions as mentions
from wassermark.meaning_editor import local_edit, sentences
from wassermark.meaning_select import capacity
from wassermark.meaning_syntax import syntax_edits
from wassermark.meaning_text import SEED, WIDTH, _Profile, _pieces, _options, apply, encode, decode
from wassermark.word_payload import BinaryBasis

ROOT = Path(__file__).parent


def load(file, part):
    manifest = json.loads((ROOT / "manifest.json").read_text())
    rows = json.loads(file.read_text())
    assert len(rows) == len(manifest["articles"])
    for row, expected in zip(rows, manifest["articles"], strict=True):
        assert {k: v for k, v in row.items() if k != "text"} == expected
        assert sha256(row["text"].encode()).hexdigest() == expected["sha256"]
    return [d for d in rows if d["part"] == part]


def syntactic(text, lang, folder):
    result = []
    for offset, s in sentences(text):
        for proposal in syntax_edits(s, lang, model_dir=folder):
            edit = local_edit(s, proposal.text, offset, proposal.kind, proposal.cost)
            if edit:
                result.append(edit)
    return tuple(result)


def information(p, edits):
    opts, _ = _options(p, _Profile(p, False, SEED), edits, WIDTH)
    whole, disjoint = BinaryBasis(), BinaryBasis()
    last = -1
    for i, x in enumerate(sorted(opts, key=lambda x: (x.end, x.start))):
        whole.add(x.delta, i)
        if x.start >= last and disjoint.add(x.delta, i):
            last = x.end
    return dict(options=len(opts), bits=round(capacity(opts), 4),
                rank=whole.rank, disjoint_rank=disjoint.rank)


def _collision(doc, edit, lang):
    if edit.kind == "mention_org":
        return None
    original = doc.text[edit.start:edit.end]
    surname = original.split()[-1]
    first = (original if edit.kind == "mention_short" else edit.text).split()[0]
    if lang == "en":
        name = "Robin" if first != "Robin" else "David"
        return f" {name} {surname} signed a letter."
    # Use a distinct male name and the observed family lemma for the probe.
    a = [p for p in doc.parse(surname) if "Surn" in p.tag and p.is_known]
    lemmas = {p.normal_form for p in a if p.tag.number == "sing"}
    if len(lemmas) != 1:
        return None
    family = next(iter(lemmas)).capitalize()
    name = "Павел" if not first.startswith("Пав") else "Иван"
    return f" {name} {family} подписал письмо."


def controls(text, edits, lang):
    result = Counter()
    doc = mentions._Document(text)
    for ed in edits:
        a, b = ed.start, ed.end
        lq, rq, mark = ("«", "»", "А. ") if lang == "ru" else ('"', '"', "A. ")
        probes = {"quote": (text[:a] + lq + text[a:b] + rq + text[b:], len(lq)),
                  "initials": (text[:a] + mark + text[a:], len(mark))}
        if example := _collision(doc, ed, lang):
            probes["competitor"] = (text + example, 0)
        for key, (changed, shift) in probes.items():
            overlap = any(e.start < b+shift and a+shift < e.end for e in mentions.mention_edits(changed))
            result[key] += 1
            result[key+"_violations"] += int(overlap)
    return result


def item(d, folder, context):
    text, lang = d["text"], d["lang"]
    p = _pieces(text)
    start = process_time()
    edits = mentions.mention_edits(text)
    elapsed = round(1000*(process_time()-start), 3)
    syntax = syntactic(text, lang, folder)
    selected, overlap = [], -1
    seen = []
    for e in edits:
        if e.start >= overlap:
            selected.append(e)
            overlap = e.end
        seen.append(dict(start=e.start, end=e.end, kind=e.kind,
                         digest=sha256(e.text.encode()).hexdigest()[:16]))
    joined = apply(text, selected)
    for protection in (False, True):
        base = _Profile(p, protection, SEED)
        value = base.value()
        for e in selected:
            value ^= base.delta(e)[2]
        assert value == _Profile(_pieces(joined), protection, SEED).value()
    if context:
        context.mkdir(parents=True, exist_ok=True)
        name = context / f"{lang}-{d['index']}.txt"
        lines = [text, "\n----\n", joined, "\n----\n"]
        for i, e in enumerate(edits):
            lines.append(str(i)+" "+text[max(0, e.start-90):e.start]
                         +"["+text[e.start:e.end]+" → "+e.text+"]"+text[e.end:e.end+90])
        name.write_text("\n".join(lines))
    sent = encode(text, "5", edits)
    if sent:
        assert decode(sent.text).message == "5"
    return dict(lang=lang, index=d["index"], words=d["words"], groups=p.n,
                variants=seen, own=information(p, edits), syntax=information(p, syntax),
                combined=information(p, syntax+edits), controls=controls(text, edits, lang),
                digit=bool(sent), cpu_ms=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("articles", type=Path)
    parser.add_argument("parser", type=Path)
    parser.add_argument("part", choices=["dev", "test"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--context", type=Path)
    parser.add_argument("--reviewed", action="store_true", help="post-holdout rerun")
    args = parser.parse_args()
    digest = sha256(Path(mentions.__file__).read_bytes()).hexdigest()
    if not args.reviewed and (ROOT / "frozen.sha256").read_text().split()[0] != digest:
        raise ValueError("Use the frozen implementation for original results or --reviewed")
    result = dict(module=digest, part=args.part, articles=[])
    if args.reviewed:
        if args.out.resolve() in {(ROOT / "dev.json").resolve(), (ROOT / "test.json").resolve()}:
            raise ValueError("Do not overwrite the original results")
        result["reviewed"] = True
    for d in load(args.articles, args.part):
        row = item(d, args.parser, args.context)
        result["articles"].append(row)
        print(d["lang"], d["index"], row["own"]["bits"], row["syntax"]["bits"],
              row["combined"]["bits"], row["controls"], flush=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
