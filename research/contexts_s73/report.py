"""S73. Aggregate the complete design once. Experimental unit = prompt topic."""
from __future__ import annotations

from itertools import product
import json
from statistics import median, stdev
import numpy as np

from research.trace_s49.audit import require, digest
from research.trace_s49.cpu import save
from research.live_trial_s55.report import row_data, get_quality
from .audit import GROUPS, thresholds, read
from .items import ARMS, HERE, jobs

CELLS = ("ar4-en", "ar4-ru", "ar-en", "fast-en")
TARGETS = (.01, .001)
MODES = ("pivot", "split", "first")
CI_SEED = 730981
DRAWS = 8192


def package(profile, translated):
    """Combine the previously validated jobs with scores and masked ratings."""
    folder = HERE / "evidence" / profile
    files = read(HERE / f"audit_{profile}.json")
    require(set(files) == {"source_manifest.json", "run.json"} |
            {n + ".jsonl" for n in GROUPS[profile]}, "missing audit file")
    for path, code in files.items():
        require(code == digest((folder / path).read_bytes()), "changed raw data")
    scores = read(HERE / f"scores_{profile}.json")
    ratings = read(HERE / f"quality_{profile}.json")
    translations = read(HERE / f"translation_{profile}.json") if translated else {}
    seen, seen_mt = set(), set()
    for family in GROUPS[profile]:
        raw = (folder / (family + ".jsonl")).read_bytes().splitlines()
        tasks = [j for j in jobs() if family == "ar4" or j["lang"] == "en"]
        for job, text in zip(tasks, raw, strict=True):
            row = json.loads(text)
            arm, lang = job["arm"], job["lang"]
            tag = family + "-" + job["source"] + "-" + arm
            require(tag not in seen and row["model"] == family and
                    all(row[k] == v for k,v in job.items() if k not in ("system", "prompt", "channel")),
                    "audit item metadata")
            seen.add(tag)
            marks = [ratings[str(i)]["rows"][tag]["marks"] for i in [1,2]]
            full = scores[tag]["measures"]
            subset = {k:v for k,v in full.items() if k != "first"}
            entry = row_data(row, dict(scores[tag], measures=subset), marks)
            expected = {"plain": set(ARMS[1:]) | {"first"}, "split": {"split","first"}}.get(arm, {arm})
            require(set(full) == expected, "reader mismatch")
            for name in set(full) & set(MODES):
                require(full[name]["thresholds"] == thresholds(lang, job, name), "wrong calibration")
                p = full[name]["values"]
                require(set(p) == {"clean","retype","replace","insert","delete","worst"} and
                        all(0 <= v <= p["worst"] <= 1 for v in p.values()), "invalid certificate")
            entry["score"] = scores[tag]
            if translated and lang == "en":
                mt = translations[tag]
                require(mt["source"] == digest(row["text"].encode()) and
                        set(mt["measures"]) == expected, "misaligned translations")
                entry["mt"] = mt
                seen_mt.add(tag)
            yield entry
    require(set(scores) == seen and all(set(i["rows"]) == seen for i in ratings.values()) and
            set(translations) == seen_mt, "unmatched observations")


def paired_cluster(differences):
    """Flip the sign for all contributions of a single topic simultaneously."""
    v = np.asarray(differences, dtype=np.int64)
    if v.shape != (9,) or np.any(abs(v) > 4):
        raise ValueError("Nine clusters of four paired units required")
    total = abs(int(v.sum()))
    signs = np.asarray(list(product((-1,1), repeat=9)))
    p = int(np.sum(np.abs(signs @ v) >= total)) / len(signs)
    indices = np.random.default_rng(CI_SEED).integers(0, 9, (DRAWS, 9))
    resamples = v[indices].sum(axis=1)/36
    return dict(p=p, delta=int(v.sum())/36, topics=v.tolist(),
                lo=float(np.quantile(resamples, .025)), hi=float(np.quantile(resamples, .975)))


def hit(entry, reader, a, part, view):
    """Detection of an edit requires detecting both input and output."""
    m = entry["score"]["measures"][reader]
    base = "normalized" if view == "normalized" else "values"
    values = m[base]
    cut = m["thresholds"][str(a)] if view == "adjusted" else a
    if part == "translated":
        after = entry["mt"]["measures"][reader][base]
    else:
        after = values[part]
    if not 0 <= after <= 1:
        raise ValueError("p out of bounds")
    return max(values["clean"], after) <= cut


def stats(entries):
    rows = [e["row"] for e in entries]
    words = [e["score"]["nwords"] for e in entries]
    counts = {k:sum(r[k] for r in rows) for k in (
        "tokens", "decisions","masked","no_previous","forwards","capped","race_s","sampler_s","partial")}
    if all("seconds" in r for r in rows):
        counts["seconds"] = sum(r["seconds"] for r in rows)
        counts["throughput"] = counts["tokens"]/counts["seconds"]
    counts["words"] = dict(median=median(words),sd=stdev(words),min=min(words),max=max(words))
    measures = {}
    for reader, example in entries[0]["score"]["measures"].items():
        time = {k: median(e["score"]["measures"][reader][k] for e in entries)
                for k in ("read_ms","check_ms") if k in example}
        views = ["raw"]
        if reader in MODES:
            views.append("adjusted")
        if "normalized" in example:
            views.append("normalized")
        metrics = {}
        for view in views:
            metrics[view] = {}
            for a in TARGETS:
                dst = {}
                for part in (*example["values"], "translated"):
                    scope = entries if part != "translated" else [e for e in entries if "mt" in e]
                    if not scope:
                        continue
                    good = [e for e in scope if hit(e, reader, a, part, view)]
                    dst[part] = dict(n=len(scope), pass_both=len(good),
                                     CF=sum(e["both"].startswith("11") for e in good),
                                     full=sum(e["both"] == "11111" for e in good))
                metrics[view][str(a)] = dst
        measures[reader] = dict(time=time, **metrics)
    return dict(n=len(rows), quality=get_quality(entries), runtime=counts, measures=measures,
                mt_failed=sum("mt" in e and e["mt"]["text"] is None for e in entries))


def gate(primary, fast):
    def evidence(arm):
        return primary[arm]["measures"][arm]["adjusted"]["0.01"]["worst"]
    h, split = evidence("pivot"), evidence("split")
    rules = {
        "certificate": split["pass_both"] >= h["pass_both"] - 3,
        "joint_delta": split["full"] >= h["full"] - 2,
        "joint_total": split["full"] >= 9,
        "fast": fast["split"]["measures"]["split"]["adjusted"]["0.01"]["worst"]["full"] >= 1,
        "relative_quality": primary["split"]["quality"]["both"]["CFLER"] >=
                            primary["plain"]["quality"]["both"]["CFLER"] - 6,
    }
    return dict(advance=all(rules.values()), conditions=rules)


def contrasts(data):
    out = {}
    for view, a, part in product(("adjusted","raw"),TARGETS,("clean","replace","insert","delete","worst")):
        for quality in (False,True):
            def passed(arm, cell, idx):
                e = data[cell,idx,arm]
                return (not quality or e["both"] == "11111") and hit(e,arm,a,part,view)
            differences = [sum(int(passed("split",cell,i))-int(passed("pivot",cell,i)) for cell in CELLS)
                           for i in range(1,10)]
            key = f"{view}_{a}_{part}_" + ("full" if quality else "signal")
            out[key] = paired_cluster(differences)
    for arm in ("plain", "pivot"):
        differences = [sum(int(data[cell,i,"split"]["both"] == "11111")
                           -int(data[cell,i,arm]["both"] == "11111")
                           for cell in CELLS) for i in range(1,10)]
        out["full_vs_" + arm] = paired_cluster(differences)
    return out


def aggregate(entries):
    table = {}
    for e in entries:
        r=e["row"]
        key=r["model"]+"-"+r["lang"], r["id"], r["arm"]
        require(key not in table,"duplicate S73 entry")
        table[key] = e
    require(set(table) == set(product(CELLS, range(1,10), ARMS)), "incomplete design")
    cells = {c:{arm:stats([table[c,i,arm] for i in range(1,10)]) for arm in ARMS}
             for c in CELLS}
    pools = {arm:stats([table[c,i,arm] for c in CELLS for i in range(1,10)]) for arm in ARMS}
    return dict(cells=cells, all=pools, gate=gate(pools,cells["fast-en"]), contrasts=contrasts(table))


def report(translated=True):
    entries = [e for profile in GROUPS for e in package(profile,translated)]
    return aggregate(entries)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-translation",action="store_true")
    early = parser.parse_args().before_translation
    outcome = report(translated=not early)
    save(HERE/("preliminary.json" if early else "report.json"),outcome)
    print(outcome["gate"])
    for arm in ("pivot","split"):
        print(arm, outcome["all"][arm]["measures"][arm]["adjusted"]["0.01"]["worst"])
    print(outcome["contrasts"]["adjusted_0.01_worst_full"])
