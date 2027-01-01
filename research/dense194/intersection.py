"""Diagnostic upper bound on new forms from concordant synonym dictionaries."""

from pathlib import Path
import json
from collections import Counter, defaultdict
import sys
from .baselines import dataset
from research.meaning_lab.graph import nets
from wassermark.meaning_graph import Graph, PROTECT, KEEP, RUS, norm
from wassermark.meaning_native import _protected_blocks
from wassermark.meaning_text import WORD_RE


def links(folder):
    syn = nets(folder)
    by = defaultdict(set)
    for w, refs in syn.items():
        for r in refs:
            if r[0] == 0:
                by[r].add(w)
    result = defaultdict(list)
    for r, group in by.items():
        for a in sorted(group):
            for b in sorted(group):
                if a == b:
                    continue
                both = len({index for index, _ in syn[a] & syn[b]}) == 2
                n, m = (sum(k == 0 for k, _ in syn[x]) for x in (a, b))
                if both or n == m == 1:
                    result[a].append((b, n, m, both))
    return result


def generate(t, blocked, graph, links, used):
    for match in WORD_RE.finditer(t):
        word = match[0]
        if not RUS.fullmatch(word) or any(blocked[match.start() : match.end()]):
            continue
        p = graph.parse(word)[0]
        if (
            not p.is_known
            or p.score < 0.44
            or p.tag.grammemes & PROTECT
            or p.tag.POS not in KEEP
            or p.tag.animacy == "anim"
        ):
            continue
        lemma = norm(p.normal_form)
        seen = set()
        for other, n, m, both in links.get(lemma, ()):
            x = graph.form(p.tag, other)
            if not x or norm(x) == norm(word) or x in seen or (*match.span(), x) in used:
                continue
            if other.startswith("не") != lemma.startswith("не") or other.endswith(
                ("ся", "сь")
            ) != lemma.endswith(("ся", "сь")):
                continue
            if graph.parse(x)[0].tag.POS != p.tag.POS:
                continue
            seen.add(x)
            yield dict(
                start=match.start(),
                end=match.end(),
                pos=p.tag.POS,
                lemma=lemma,
                other=other,
                both=both,
                mono=n == m == 1,
                n=n,
                m=m,
                target=x,
                window=t[max(0, match.start() - 35) : match.start()]
                + "["
                + word
                + " → "
                + x
                + "]"
                + t[match.end() : match.end() + 30],
            )


def run(models, wordnets, inp, base, out):
    graph = Graph(models / "graph.json")
    runtime = links(wordnets)
    rows = []
    for doc, text in dataset(inp):
        cache = json.loads((base / (doc + ".json")).read_text())["bank"]
        used = {(e["start"], e["end"], e["text"]) for e in cache}
        rows.extend(
            dict(doc=doc, **r) for r in generate(text, _protected_blocks(text), graph, runtime, used)
        )
    with out.open("w") as stream:
        for x in rows:
            print(json.dumps(x, ensure_ascii=False), file=stream)
    for key in ("both", "mono", "both+mono"):
        chosen = [x for x in rows if all(x[k] for k in key.split("+"))]
        print(
            key,
            len(chosen),
            len(set((x["doc"], x["start"]) for x in chosen)),
            Counter(x["pos"] for x in chosen),
            Counter(x["lemma"] for x in chosen).most_common(10),
        )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
