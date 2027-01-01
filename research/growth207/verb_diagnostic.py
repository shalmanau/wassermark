"""Third development pilot. Structural availability and exact extra capacity."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median, mean

from wassermark.meaning_boundary import bound
from wassermark.meaning_editor import local_edit
from wassermark.meaning_flex import _agrees
from wassermark.meaning_linearize import _topology
from wassermark.meaning_syntax import _agreement, _inflect, _load, parse_session
from wassermark.meaning_text import Edit

from . import pilot, verbs
from .novel import novel


def adverbial(t, ms, off, stages):
    fan, spans = _topology(t)
    for i, x in enumerate(t):
        h = x.head
        if (
            x.rel != "advcl" or h <= i or "VerbForm=Conv" not in x.feats
            or "Aspect=Perf" not in x.feats
        ):
            continue
        stages["before"] += 1
        if i or not spans[i] or t[h].rel != "root" or "Tense=Past" not in t[h].feats:
            continue
        stages["past"] += 1
        if "VerbForm=Fin" not in t[h].feats or "Voice=Pass" in t[h].feats:
            continue
        sub = [k for k in fan[h] if t[k].rel == "nsubj"]
        if len(sub) != 1 or not spans[sub[0]] or not _agrees(t, fan, h, sub[0]):
            continue
        k = sub[0]
        stages["subject"] += 1
        a, b = spans[k]
        if (
            a < 3 or b != h or t[a - 1].word != "," or spans[0][1] not in (a, a - 1)
            or any(z.pos in ("PART", "CCONJ", "PUNCT", "VERB") for z in t[1 : a - 1])
            or any(z.pos not in ("NOUN", "PRON", "PROPN", "ADJ") for z in t[a:b])
            or any(t[p].pos == "PART" for p in fan[h])
        ):
            continue
        stages["attached"] += 1
        agreement = _agreement(t[k])
        if not agreement:
            continue
        value = _inflect(
            x.word, {"GRND", "perf"}, {"VERB", "perf", "past", "indc"} | agreement[0],
        )
        if not value:
            continue
        stages["inflected"] += 1
        s = ms[0].string
        nom = s[ms[a].start() : ms[b - 1].end()]
        head = nom[0].upper() + nom[1:] + " " + value
        modified = head + s[ms[0].end() : ms[a - 1].start()] + ", а затем " + s[ms[h].start() :]
        e = local_edit(s, modified, off, "growth-converb", 1.6)
        if e:
            yield e


def diagnostic(folder, work):
    model = pilot.load(work / "verbs.json.gz")
    parser = _load("ru", (folder / "parser").resolve())
    stages = Counter()
    summaries = []
    for line in (work / "dev.jsonl").read_text().splitlines():
        row = json.loads(line)
        text = row["text"]
        base = json.loads((work / "base" / f"{row['id']}.json").read_text())
        bank = [Edit(**v) for v in base["bank"]]
        pools = {"raw": [], "paired": [], "attested": [], "converb": []}
        with parse_session():
            for off, s, ms, t in pilot.sources(text, folder, parser):
                pools["converb"].extend(adverbial(t, ms, off, stages))
                for v in verbs.forms(t):
                    a, b = off + ms[v.start].start(), off + ms[v.end - 1].end()
                    e = Edit(a, b, " ".join(v.tokens), 1.25, "growth-" + v.kind)
                    pools["raw"].append(e)
                    if verbs.paired(t, v, parser):
                        pools["paired"].append(e)
                        if verbs._norm(t[v.head].lemma) in model:
                            pools["attested"].append(e)
        stats = {}
        for name, candidates in pools.items():
            add = list(novel(text, bank, candidates))
            stats[name] = dict(
                proposed=len(candidates), count=len(add),
                delta=bound(text, bank + add) - base["capacity"],
            )
        summaries.append(stats)
    total = {}
    for key in summaries[0]:
        gains = [s[key]["delta"] for s in summaries]
        total[key] = dict(
            proposed=sum(s[key]["proposed"] for s in summaries),
            n=sum(s[key]["count"] for s in summaries),
            median=median(gains), mean=mean(gains),
        )
    result = dict(total=total, converb_stages=stages, articles=summaries)
    print(total, stages)
    (work / "verb_diagnostic.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("work", type=Path)
    diagnostic(**vars(cli.parse_args()))
