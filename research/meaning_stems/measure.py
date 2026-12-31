"""Run clean writes first. Measure S137 corrections separately on frozen pairs."""

from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
import sys

from research.meaning_teacher.evaluate import docs, valid
from wassermark.meaning_bag import Reading
from wassermark.meaning_text import Edit, words

from .channel import MODES, MorphBag, Morphology, basis, envelope

HERE = Path(__file__).parent
VERSIONS = {
    "pymorphy3": "2.0.6",
    "pymorphy3-dicts-ru": "2.4.417150.4580142",
    "bchlib": "2.1.3",
}
GROUPS = {
    "test": ("teacher", "E1", 2, "h", 37, 12),
    "testlong": ("teacher-long", "E3", 6, "да", 75, 6),
}


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def attempt(codec, reader, source, edits, message):
    info = envelope(codec, source, edits)
    width, target, options, _ = codec.problem(source, edits, message)
    space = basis(options)
    outside = bool(space.reduce(target)[0])
    report, encoded = codec.write(source, edits, message)
    assert width == report["width"] and space.rank <= info["rank"]
    info.update(projected_rank=space.rank, options=report["options"],
                path_bound=report["bound"], outside_span=outside)
    if encoded is not None:
        assert not outside
        assert reader.read(encoded.text) == Reading(message, 0)
        info.update(outcome="written", edits=len(encoded.edits), text_sha256=digest(encoded.text))
    elif outside:
        info["outcome"] = "outside_span"
    elif report["bound"] + 5 < width:
        info["outcome"] = "capacity_cutoff"
    elif not target:
        info["outcome"] = "empty_solution"
    else:
        info["outcome"] = "selection_failed"
    return info


def clean_writes(work, codecs):
    history = {d["id"]: d for d in read_json(HERE.parent / "meaning_bag/result.json")}
    # Reader receives only rendered text, with a separate process-local parser cache.
    parsing = Morphology()
    readers = {k: MorphBag(*k, parsing) for k in codecs}
    result = []
    for doc in docs(work):
        name, source = doc["id"], doc["text"]
        group = {4: "test", 9: "testlong"}[doc["paragraphs"]]
        folder, profile, t, message, width, _ = GROUPS[group]
        path = work / folder / (name + ".json")
        checksum = sha256(path.read_bytes()).hexdigest()
        assert checksum == history[name]["sha"]
        proposals = [Edit(**item) for item in read_json(path)]
        edits = [e for e in proposals if valid(source, e)]
        reference, = [r for r in history[name]["trials"]
                      if r["t"] == t and r["message"] == message]
        assert reference["width"] == width
        modes = {m: attempt(codecs[t, m], readers[t, m], source, edits, message)
                 for m in MODES}
        control = modes["word"]
        assert bool(control.get("text_sha256")) == reference["success"]
        assert control.get("text_sha256") == reference.get("digest")
        assert control["path_bound"] == reference["bound"]
        assert control["options"] == reference["options"]
        result.append(dict(id=name, group=group, profile=profile, message=message, width=width,
                           source_sha256=doc["sha256"], proposals_sha256=checksum,
                           valid=len(edits), modes=modes))
    return result


def noise_on_old_pairs(work, codecs):
    result = []
    for row in read_json(HERE.parent / "meaning_copyedit/result.json")["rows"]:
        index = row["index"]
        name = f"{index:03}.txt"
        first, second = work / "proofread" / name, work / "proofread-out" / name
        _, profile, t, message, _, _ = GROUPS[row["group"]]
        assert row["method"] in (profile, "ordinary") and row["expected"] == message
        pair = dict(index=index, id=row["id"], group=row["group"], method=row["method"])
        result.append(pair)
        if row["outcome"] == "refused":
            assert not first.exists() and not second.exists()
            pair["refused"] = True
            continue
        a, b = first.read_text(encoding="utf-8"), second.read_text(encoding="utf-8")
        assert (digest(a), digest(b)) == (row["original"], row["edited"])
        modes = {m: codecs[t, m].noise(a, b) for m in MODES}
        assert modes["word"]["parity"] == row["parity"]
        changed = words(a) != words(b)
        assert changed == bool(row["distance"])
        pair.update(changed=changed, modes=modes)
    return result


def summarize_attempts(writes, width):
    return dict(total=len(writes), ceiling_median=round(median(w["ceiling"] for w in writes), 4),
                ceiling_at_width=sum(w["ceiling"] >= width for w in writes),
                rank_median=median(w["rank"] for w in writes),
                full_projected_rank=sum(w["projected_rank"] == width for w in writes),
                written=sum(w["outcome"] == "written" for w in writes),
                outcomes=dict(Counter(w["outcome"] for w in writes)))


def summarize_pairs(rows, mode, t, written):
    pairs = [p for p in rows if not p.get("refused")]
    changed = [p for p in pairs if p["changed"]]
    result = dict(total=len(rows), pairs=len(pairs), changed=len(changed))
    for measurement in ("parity", "flips"):
        small = {p["id"] for p in changed if p["modes"][mode][measurement] <= t}
        result[measurement] = dict(
            median=median(p["modes"][mode][measurement] for p in pairs),
            median_changed=median(p["modes"][mode][measurement] for p in changed),
            within=sum(p["modes"][mode][measurement] <= t for p in pairs),
            within_changed=len(small),
            overlap_with_clean_write=len(small & written),
        )
    return result


def summarize(writes, pairs):
    groups = {}
    for group, (_, profile, t, _, width, count) in GROUPS.items():
        docs_in_group = {w["id"]: w for w in writes if w["group"] == group}
        assert len(docs_in_group) == count
        by_method = {}
        for tag in (profile, "ordinary"):
            rows = [p for p in pairs if p["group"] == group and p["method"] == tag]
            assert len(rows) == count and {p["id"] for p in rows} == set(docs_in_group)
            by_method[tag] = rows
        groups[group] = {}
        for mode in MODES:
            trials = {name: doc["modes"][mode] for name, doc in docs_in_group.items()}
            written = {name for name, item in trials.items() if item["outcome"] == "written"}
            old = {tag: summarize_pairs(rows, mode, t, written) for tag, rows in by_method.items()}
            overlap = old[profile]["flips"]["overlap_with_clean_write"]
            groups[group][mode] = dict(clean=summarize_attempts(list(trials.values()), width),
                                      old=old, follow_up=overlap * 2 >= count)
    return groups


def measure(work):
    versions = {name: version(name) for name in VERSIONS}
    assert versions == VERSIONS, versions
    parser = Morphology()
    codecs = {(t, m): MorphBag(t, m, parser) for t in (2, 6) for m in MODES}
    writes = clean_writes(work, codecs)
    pairs = noise_on_old_pairs(work, codecs)
    summary = summarize(writes, pairs)
    for group, table in summary.items():
        profile = GROUPS[group][1]
        for mode, row in table.items():
            clean, old = row["clean"], row["old"][profile]
            print(group, mode, clean["ceiling_median"], clean["written"],
                  old["parity"]["median_changed"], old["flips"]["within_changed"],
                  old["flips"]["overlap_with_clean_write"], row["follow_up"])
    return dict(versions=versions, summary=summary, clean_writes=writes, old_pairs=pairs)


if __name__ == "__main__":
    result = measure(Path(sys.argv[1]))
    (HERE / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
