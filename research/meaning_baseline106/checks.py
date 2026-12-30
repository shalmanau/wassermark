"""Recompute S106-U counts using only the reports and the article index."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

from .runner import (ALIGNED, BLOCK, HERE, LIMIT, MESSAGES, MODEL_SHA, PARAMS, PLAN_SHA, SOURCE_SHA,
                     SPLITS, STOP_SHA, binary, damage, read, segments, typography, verify,
                     words, write)
from .separators import restore


def synthetic():
    class Tokenizer:
        @staticmethod
        def encode(s, truncation=False):
            assert not truncation
            return list(range(len(s) + 2))

    class Codec:
        _tokenizer = Tokenizer()

        def __init__(self):
            self.calls = []

        def __call__(self, source, bits, **params):
            assert params == PARAMS
            self.calls.append(bits)
            return dict(encoded_message=bits[:5].ljust(5, "0"), stego_text=source)

        @staticmethod
        def decode(text, **params):
            assert params == PARAMS
            return {"decoded_message": {"Первый.":"01101", "Второй.":"00000"}[text]}

    source = "Первый.\n\nВторой.\n\nТретий."
    sender = Codec()
    assert binary("h") == "01101000"
    out, raw, tx = write(sender, source, binary("h"))
    assert out == raw == source and tx["capacity"] == [5, 5]
    assert sender.calls == [binary("h"), "000"]
    assert read(Codec(), out, 8)["bits"] == binary("h")
    write(sender, source, binary("h"), full=True)
    assert sender.calls[-1] == ""
    assert read(Codec(), "Первый.", 8)["status"] == "short"
    for word in ("я", "оченьдлинноеслово"):
        line = " ".join([word] * (BLOCK + 2))
        source = line + "\n\n" + word
        parts = list(segments(source, Tokenizer()))
        assert all(size <= LIMIT for _, _, size in parts)
        assert tuple(t for a, b, _ in parts for t in words(source[a:b])) == words(source)
        assert parts[-1][1] == len(source)
    assert typography("Из-за воды.", "Из - за жары .") == "Из-за жары."
    assert typography("Из-за воды.", "Из за жары.") == "Из за жары."
    assert restore("В июне — июле", "В мае июле") == ("В мае — июле", True)
    assert restore("В июне", "Июль") == ("Июль", False)
    assert damage("Пример, да.", 0) == "случай, да."
    assert damage("Пример, да.", 1) == "Пример, пример."


def load(path):
    return json.loads(path.read_bytes())


def check_read(rx, target):
    assert set(rx["bits"]) <= set("01")
    assert len(rx["bits"]) <= len(target)
    if rx["status"] in ("ok", "wrong"):
        assert len(rx["bits"]) == len(target)
        assert (rx["status"] == "ok") == (rx["bits"] == target)
    else:
        assert len(rx["bits"]) < len(target)
    assert all(0 < n <= LIMIT for n in rx["sizes"])


def check_trial(trial, target):
    tx = trial["tx"]
    assert tx["written"] == min(len(target), sum(tx["capacity"]))
    assert all(0 < n <= LIMIT for n in tx["sizes"])
    assert len(tx["sizes"]) == len(tx["capacity"])
    assert (tx["status"] == "ok") == (tx["written"] == len(target))
    check_read(trial["rx"], target)
    assert trial["success"] == (tx["status"] == trial["rx"]["status"] == "ok")


def labels():
    with (HERE / "annotations.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == 18 and all(row["prefix_example"] for row in rows)
    return {row["id"]:row["labels"].replace(" ", "") for row in rows}


def check_variants(variants, trial, mode):
    n = trial["words"]
    positions = dict(first=0, middle=n//2, last=n-1)
    if mode == "prefix":
        positions.update({f"edit{i}":e[2] for i,e in enumerate(trial["edits"])})
    assert set(variants) == set(positions) | {"upper", "words", "spaces"}
    for k, pos in positions.items():
        assert variants[k]["index"] == pos
    for rx in variants.values():
        check_read(rx, binary("h"))


def check_configuration(report):
    assert report["plan"] == PLAN_SHA and report["model"] == MODEL_SHA
    assert report["upstream"] == SOURCE_SHA and report["stopwords"] == STOP_SHA
    assert report["params"] == PARAMS and report["block"] == BLOCK and report["limit"] == LIMIT


def verify_reports(folder, main_only=False):
    main, control = load(folder / "run.json"), load(folder / "separators.json")
    verify(HERE / "PLAN.md", PLAN_SHA)
    check_configuration(main)
    audit = labels()
    docs = [(name, d) for name in SPLITS for d in load(HERE.parent/"meaning_studio"/f"{name}.json")]
    assert len({d["id"] for _, d in docs}) == len(audit)
    for (name, doc), row, check in zip(docs, main["rows"], control["rows"], strict=True):
        assert doc["id"] == row["id"] == check["id"]
        assert doc["sha256"] == row["source"]
        assert doc["words"] == row["words"]
        assert name == row["split"]
        assert check["shared_words"]
        check_read(row["source_rx"], binary("h"))
        tags = audit[row["id"]]
        assert set(tags) <= set("AMFGB") and len(tags) == len(row["full"]["edits"])
        assert row["prefix"]["edits"] == row["full"]["edits"][:len(row["prefix"]["edits"])]
        for mode in ("prefix", "full"):
            trial = row[mode]
            check_trial(trial, binary("h"))
            check_read(trial["raw_rx"], binary("h"))
            check_read(check[mode]["rx"], binary("h"))
            assert check[mode]["changed"] == (check[mode]["output"] != trial["output"])
            assert trial["words"] == row["words"]
            assert all(i == k and j == l == i+1 for i,j,k,l in trial["edits"])
            assert trial["success"] == ("attacks" in trial)
            if trial["success"]:
                check_variants(trial["attacks"], trial, mode)
            if not check[mode]["changed"]:
                assert check[mode]["rx"]["bits"] == trial["rx"]["bits"]
                assert check[mode]["rx"]["status"] == trial["rx"]["status"]
            elif mode == "prefix" and check[mode]["rx"]["status"] == "ok":
                check_variants(check[mode]["attacks"], trial, mode)
    extra = [{} for _ in docs]
    messages = []
    if not main_only:
        for filename, payloads in (("extra.json", MESSAGES), ("aligned.json", ALIGNED)):
            if filename == "aligned.json" and not (folder / filename).exists():
                continue
            report = load(folder / filename)
            check_configuration(report)
            messages.extend(payloads)
            for original, row, summary in zip(main["rows"], report["rows"], extra, strict=True):
                assert all(row[k] == original[k] for k in ("split", "id", "words", "source"))
                for msg in payloads:
                    check_trial(row[msg], binary(msg))
                    summary[msg] = row[msg]
    return main["rows"], control["rows"], extra, audit, messages


def counts(trials):
    return dict(Counter(rx["status"] for rx in trials))


def medians(rows):
    return {f"{side}_{unit}":round(median(r[side][unit] for r in rows), 4)
            for unit in ("seconds", "cpu") for side in ("tx", "rx")}


def variants_table(variants):
    for name in ("first", "middle", "last", "upper", "words", "spaces"):
        print(name, counts(v[name] for v in variants))
    print("inside", counts(rx for v in variants for key,rx in v.items() if key.startswith("edit")))


def describe_positions(path, rows, audit):
    observed = load(path)["rows"]
    for split in SPLITS:
        counts_by_type = Counter()
        slots = {key:[] for key in ("payload", "mixed", "padding", "any_payload")}
        for row, traced in zip(rows, observed, strict=True):
            assert row["id"] == traced["id"]
            if row["split"] != split:
                continue
            tags = {key:[] for key in slots}
            total = edits = 0
            for entry in traced["slots"]:
                width = entry["candidates"].bit_length() - 1
                assert width > 0
                kind = "payload" if total + width <= 8 else "mixed" if total < 8 else "padding"
                total += width
                counts_by_type[kind] += 1
                if entry["edit"] is not None:
                    assert entry["edit"] == edits
                    label = audit[row["id"]][edits]
                    edits += 1
                    tags[kind].append(label)
                    if kind != "padding":
                        tags["any_payload"].append(label)
            assert [total] == row["prefix"]["tx"]["capacity"]
            assert edits == len(row["prefix"]["edits"])
            for kind, values in tags.items():
                slots[kind].append("".join(values))
        print(split, "carrier counts", counts_by_type)
        for kind, documents in slots.items():
            print(kind, "edits", sum(map(len, documents)), Counter("".join(documents)),
                  "documents with F/B", sum(bool(set(t) & set("FB")) for t in documents),
                  "documents with F/G/B", sum(bool(set(t) & set("FGB")) for t in documents))


def describe(rows, control, extra, audit, messages):
    for split in SPLITS:
        selected = [i for i,r in enumerate(rows) if r["split"] == split]
        print(split, len(selected), "documents,", sum(rows[i]["words"] for i in selected), "words")
        print("orig", counts(rows[i]["source_rx"] for i in selected))
        for mode in ("prefix", "full"):
            group = [rows[i][mode] for i in selected]
            tags = [audit[rows[i]["id"]][:len(rows[i][mode]["edits"])] for i in selected]
            print(mode, "tx", counts(t["tx"] for t in group), "rx", counts(t["rx"] for t in group))
            print("raw", counts(t["raw_rx"] for t in group),
                  "preserved", counts(control[i][mode]["rx"] for i in selected))
            print("timing", medians(group))
            capacities = [sum(t["tx"]["capacity"]) for t in group]
            print("capacity", sum(capacities), "range", min(capacities), max(capacities),
                  "padded", sum(capacities) - sum(t["tx"]["written"] for t in group))
            print("edits", sum(map(len, tags)), "median", median(map(len, tags)),
                  "range", min(map(len, tags)), max(map(len, tags)), Counter("".join(tags)))
            print("documents with change of content", sum(bool(set(t) & set("FB")) for t in tags))
            print("documents with major language issue", sum(bool(set(t) & set("GB")) for t in tags))
            print("joint", sum(r["success"] and not set(t) & set("FGB")
                               for r,t in zip(group, tags, strict=True)))
            variants_table([t["attacks"] for t in group if t["success"]])
        print("preserved prefix")
        variants_table([(control[i] if control[i]["prefix"]["changed"] else rows[i])["prefix"]["attacks"]
                        for i in selected if control[i]["prefix"]["rx"]["status"] == "ok"
                        and rows[i]["prefix"]["tx"]["status"] == "ok"])
        for msg in messages:
            group = [extra[i][msg] for i in selected]
            print(repr(msg), len(binary(msg)), "bits", counts(t["tx"] for t in group),
                  counts(t["rx"] for t in group), "joint technical", sum(t["success"] for t in group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, default=HERE, nargs="?")
    parser.add_argument("--main-only", action="store_true", help="Only the h experiments")
    args = parser.parse_args()
    synthetic()
    data = verify_reports(args.folder, args.main_only)
    describe(*data)
    if (args.folder / "positions.json").exists():
        describe_positions(args.folder / "positions.json", data[0], data[3])
