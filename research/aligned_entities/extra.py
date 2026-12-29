"""S23c+, fixed candidate screen and transfer check, independent of watermarks."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from research.bilingual_prose.prepare import sha, translated
from wassermark import event_extra as extra, event_text as base

HERE = Path(__file__).parent
CANDIDATES = HERE / "extra.json"
DESTINATION = Path(extra.__file__).with_suffix(".json")
OLD = 161
N = extra.Q - OLD
SEED = 471973


def candidates():
    source = json.loads(CANDIDATES.read_bytes())
    if len(source) != 3 or any(len(row) != 40 for row in source):
        raise ValueError("Expected 40 candidates per role")
    extra._extend(source)
    return source


def verify_sources(ssa, wheel):
    """Check aggregates locally. Never access records of individuals."""
    extra_rows = candidates()
    table = re.findall(r"<td >(\w+)</td>", ssa.read_text())
    if len(table) != 400:
        raise ValueError("SSA table format changed")
    name_ranks = [table[int(i >= 20)::2].index(row["en"]) + 1
                  for i, row in enumerate(extra_rows[0])]
    if sha(wheel) != "24fdaaeaf236f88786dec8c0ab55447f5f7f95ef6c094e79fa9ef74114ea1fe2":
        raise ValueError("Expected geonamescache 2.0.0 wheel")
    with ZipFile(wheel) as archive:
        cities = json.loads(archive.read("geonamescache/data/cities15000.json"))
    geo_ids = []
    for row in extra_rows[1]:
        hits = [i for i, city in cities.items() if city["name"] == row["en"]
                and city["population"] >= 750000 and row["ru"] in city["alternatenames"]]
        if len(hits) != 1:
            raise ValueError(f"Ambiguous or missing GeoNames match for {row['en']}")
        geo_ids.append(hits[0])
    return {"ssa_sha256": sha(ssa), "ssa_ranks": name_ranks, "geo_ids": geo_ids}


def prompts(table, ids, lang, dev):
    columns = np.asarray(ids).T
    shifts = ((0, 0), (7, 17)) if dev else ((3, 11), (15, 5))
    for j, (city, item) in enumerate(shifts):
        for i in range(len(columns)):
            row = (int(columns[i, 0]), int(columns[(i + city) % len(columns), 1]),
                   int(columns[(i + item) % len(columns), 2]))
            (x, y, z), = base.terms([row], lang, dictionary=table)
            if lang == "en":
                obj = base.article(z)
                if dev:
                    verb = ("orders", "chooses")[j]
                    phrase = f"{x} from {y} {verb} {obj}."
                elif j == 0:
                    phrase = f"Today {x} from {y} wants to buy {obj}."
                else:
                    phrase = f"The order for {obj} came from {x} in {y}."
            elif dev:
                verb = ("заказывает", "выбирает")[j]
                phrase = f"{x} из {y} {verb} {z}."
            elif j == 0:
                phrase = f"Сегодня {x} из {y} хочет купить {z}."
            else:
                phrase = f"{z.capitalize()} сегодня заказывает {x} из {y}."
            yield j, row, phrase


def groups(dev):
    if dev:
        return {"dev": [list(range(OLD, OLD + 40))] * 3}
    rng = np.random.default_rng(SEED)
    controls = [rng.permutation(OLD)[:N].tolist() for _ in range(3)]
    return {"new": [list(range(OLD, OLD+N))] * 3, "old": controls}


def preflight(table, lexicon, lists, dev):
    if not base.aliases().items() <= lexicon.items():
        raise ValueError("Old alias changed")
    for word, (role, symbol) in lexicon.items():
        expected = tuple(symbol if j == role else None for j in range(3))
        if base.extract(word, lexicon=lexicon) != (expected,):
            raise ValueError(f"Incorrect parse for {word}")
    for lang in ("en", "ru"):
        for ids in lists.values():
            for _, row, line in prompts(table, ids, lang, dev):
                default = base.render([row], lang, dictionary=table)
                for text in (line, default):
                    if base.extract(text, lexicon=lexicon) != (row,):
                        raise ValueError(f"Phrase lost information: {text}")


def tally(rows):
    by_role = [Counter() for _ in range(3)]
    for record in rows:
        got = record["read"]
        for role, expected in enumerate(record["row"]):
            if len(got) != 1 or got[0][role] is None:
                status = "missing"
            elif got[0][role] != expected:
                status = "wrong"
            else:
                status = "correct"
            by_role[role][status] += 1
    return dict(n=len(rows), exact=sum(r["read"] == (r["row"],) for r in rows),
                cells=sum(role["correct"] for role in by_role), by_role=by_role)


def evaluate(models, dev, cache):
    import gc
    import torch

    torch.set_num_threads(1)
    if dev:
        table, lexicon = extra._extend(candidates())
    else:
        table, lexicon = extra.vocabulary(), extra.aliases()
    lists = groups(dev)
    preflight(table, lexicon, lists, dev)
    report = dict(sha256=sha(CANDIDATES if dev else DESTINATION), aliases=len(lexicon),
                  lists=lists, metadata={}, summary={}, rows=[])
    for direction in ("en-ru", "ru-en"):
        lang = direction[:2]
        raw = [(label, j, row, line) for label, ids in lists.items()
               for j, row, line in prompts(table, ids, lang, dev)]
        results, info = translated([[r[-1] for r in raw]], models / direction, direction)
        report["metadata"][direction] = info
        this = []
        for (group, j, row, phrase), response in zip(raw, results[0], strict=True):
            this.append(dict(group=group, template=j, row=row, source=phrase, text=response,
                             direction=direction, read=base.extract(response, lexicon=lexicon)))
        report["rows"].extend(this)
        summaries = {group:tally([r for r in this if r["group"] == group]) for group in lists}
        if not dev:
            new, old = summaries["new"], summaries["old"]
            if new["n"] != old["n"] or new["n"] != 52:
                raise ValueError("Changed test size")
            summaries["gate"] = dict(retention=5*new["cells"] >= 12*new["n"],
                                     rows=2*new["exact"] >= new["n"],
                                     difference=10*(old["cells"]-new["cells"]) <= 3*new["n"])
        report["summary"][direction] = summaries
        gc.collect()
    if dev:
        additions, ranks = select(report["rows"])
        report["ranks"] = ranks
        export(additions)
        report["output_sha256"] = sha(DESTINATION)
    cache.mkdir(parents=True, exist_ok=True)
    name = "dev" if dev else "test"
    (cache / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if dev:
        print("selected", ranks, sha(DESTINATION))


def select(rows):
    source = candidates()
    if len(rows) != 160:
        raise ValueError("Expected 160 screening sentences")
    ranks, additions = [], []
    for role, records in enumerate(source):
        votes = Counter()
        seen = Counter()
        for row in rows:
            expected = row["row"][role]
            seen[expected] += 1
            if len(row["read"]) == 1 and row["read"][0][role] == expected:
                votes[expected] += 1
        if seen != Counter({i:4 for i in range(OLD, OLD + 40)}):
            raise ValueError("Unbalanced screening set")
        chosen = []
        partitions = [range(20), range(20, 40)] if role == 0 else [range(40)]
        for partition in partitions:
            order = sorted(partition, key=lambda i:(-votes[i+OLD], i))
            chosen.extend(order[:N//len(partitions)])
        ranks.append({"selected":chosen, "score":[votes[i] for i in range(OLD, OLD+40)]})
        additions.append([records[i] for i in chosen])
    return additions, ranks


def export(additions):
    extra._extend(additions)
    text = json.dumps(additions, ensure_ascii=False, separators=(",", ":"))+"\n"
    if DESTINATION.is_file() and DESTINATION.read_text() != text:
        raise ValueError("Would overwrite a different frozen vocabulary")
    DESTINATION.write_text(text)


def localized(report):
    """Correct detections accompanied by an alias in the target writing system."""
    words = extra.aliases()
    forms = {direction:{group:[0,0,0] for group in ("new", "old")}
             for direction in ("en-ru","ru-en")}
    for row in report["rows"]:
        if len(row["read"]) != 1:
            continue
        target = "[а-я]+" if row["direction"] == "en-ru" else "[a-z]+"
        hits = {words.get(token) for token in re.findall(r"[^\W\d_]+", base.normalize(row["text"]))
                if re.fullmatch(target, token)}
        for role, expected in enumerate(row["row"]):
            if (role, expected) in hits and row["read"][0][role] == expected:
                forms[row["direction"]][row["group"]][role] += 1
    return forms


def inversion_audit(report):
    """Post hoc diagnostic of a concrete error, not a general relation extractor."""
    suspect = []
    counts = {}
    for pair in ("en-ru", "ru-en"):
        for group in ("new", "old"):
            for template in range(2):
                block = [row for row in report["rows"] if row["direction"] == pair
                         and row["group"] == group and row["template"] == template]
                exact = [r for r in block if r["read"] == [r["row"]]]
                counts[pair, group, template] = len(exact)
                if (pair, group, template) != ("ru-en", "new", 1):
                    continue
                for index, row in enumerate(block):
                    match = re.match(r"^(?:the )?([a-z]+)(?: is|'s) (?:today )?ordering ",
                                     row["text"].lower())
                    if match and row in exact and extra.aliases().get(match[1]) == (2, row["row"][2]):
                        suspect.append(index)
    return counts, suspect


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sources", "check", "dev", "test", "localized"))
    parser.add_argument("first", type=Path, nargs="?")
    parser.add_argument("second", type=Path, nargs="?")
    opt = parser.parse_args()
    if opt.stage == "sources":
        print(verify_sources(opt.first, opt.second))
    elif opt.stage == "localized":
        result = json.loads(opt.first.read_bytes())
        print(localized(result))
        print(inversion_audit(result))
    elif opt.stage == "check":
        preflight(*extra._extend(candidates()), groups(True), True)
        if DESTINATION.exists():
            preflight(extra.vocabulary(), extra.aliases(), groups(False), False)
        print("checked all aliases and phrases")
    else:
        evaluate(opt.first, opt.stage == "dev", opt.second)
