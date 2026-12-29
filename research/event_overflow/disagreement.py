"""Compare the sealed S37-G review with extracted rows and a second content audit."""
from collections import Counter
import json

from wassermark import event_extra as lex
from .tasks import HERE, TARGETS, cases


def count(rows, positions):
    states = Counter()
    reasons = Counter()
    full = Counter()
    for r in rows:
        status = [r["manual"][t] for t in positions]
        matched = [r["found"][t] for t in positions]
        for j, t in enumerate(positions):
            states[status[j]+matched[j]] += 1
            if matched[j] == "0" and status[j] != "E":
                category = r["notes"][str(t+1)].split()[1]
                assert category in ("name", "city", "mix", "item", "morph", "split")
                reasons[status[j]+"_"+category] += 1
        full[("E" if "E" in status else "A" if "A" in status else "S")
             + str(int(all(x=="1" for x in matched)))] += 1
    return dict(order=states, reasons=reasons, group=full)


def summarize(rows):
    exact = [r["id"] for r in rows if r["found"]=="1111"]
    full = [r["id"] for r in rows if r["blind"]=="1"]
    missed = [i for i in full if i not in exact]
    strict = [r["id"] for r in rows if r["manual"]=="SSSS"]
    loose = [r["id"] for r in rows if "E" not in r["manual"]]
    return dict(n=len(rows), source=count(rows, range(2)), additions=count(rows, (2, 3)),
                all=count(rows, range(4)), exact=exact, blind=full, blind_missing=missed,
                strict=strict, plausible=loose,
                blind_disagrees_strict=sorted(set(full)^set(strict)),
                blind_disagrees_plausible=sorted(set(full)^set(loose)))


def audit():
    archive = json.loads((HERE/"external.json").read_bytes())["records"]
    outputs = {r["id"]:r["text"] for r in map(json.loads,(HERE/"outputs.jsonl").read_bytes().splitlines())}
    grades = json.loads((HERE/"review128.json").read_bytes())
    content = list(cases())
    rows = []
    for r in archive:
        if not r["grade"]:
            continue
        i = r["id"]
        c = content[r["case"]]
        expected = c["original"] + c["new"]
        obs = lex.extract(outputs[i])
        found = "".join(str(int(x in obs)) for x in expected)
        assert found.count("1") == r["core"] + r["added"]
        assert (found == "1111") == r["exact"]
        status, notes = grades[str(i)]
        assert len(status) == 4 and set(status) <= set("SAE")
        for j, h in enumerate(found):
            if h == "0":
                assert notes[str(j+1)].startswith(status[j])
        rows.append(dict(id=i, lang=r["target"], marked=r["marked"], found=found, blind=r["grade"][0],
                         manual=status, notes=notes, decoded=r["states"]["0.001"]["R10c+S37"]))
    assert len(rows)==len(grades)==32
    summary = {}
    for lang in (*TARGETS, "all"):
        group = [r for r in rows if lang=="all" or r["lang"]==lang]
        summary[lang] = dict(total=summarize(group),
                             marked=summarize([r for r in group if r["marked"]]))
        print(lang, summary[lang]["total"])
    result = dict(summary=summary, checks=[{k:v for k, v in r.items() if k != "notes"} for r in rows])
    (HERE/"disagreement.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


if __name__ == "__main__":
    audit()
