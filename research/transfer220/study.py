"""One unforeseen local edit, optionally after a complete forward pass."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter
from research.holdout198.attacks import local
from research.landmark214.graph import Multi
from research.landmark214.observation import table
from research.landmark214.check import draw
from research.landmark214.live import load, receive
from research.mixtures212.probe import Variant, materialize, article
from research.outer217.outer import marker, decode
from research.stress198.generate import Transform
from research.stress198.protocol import Packet, digest
from wassermark.meaning_text import words

RESEARCH = Path(__file__).resolve().parents[1]


def paired(text, edits):
    if not edits:
        return
    x, y = edits["phrase"]
    u, v = edits["word"]
    if x and y and text.count(x) == 1:
        yield "phrase", text.replace(x, y, 1)
    if u and v:
        if text.count(u) == 1:
            yield "natural", text.replace(u, v, 1)
        elif x and text.count(x) == 1 and x.count(u) == 1:
            yield "natural", text.replace(x, x.replace(u, v, 1), 1)


def probes(doc, path, pairs, rt):
    choice = [Variant(j, 0, 0, 0) for j in path]
    for h, prefix in [(0, ""), (-1, "full_")]:
        text = materialize(doc, choice, h)
        yield prefix + "control", text, text
        if not h:
            for k, t in paired(text, pairs):
                yield k, text, t
            if any(path):
                reset = path.copy()
                reset[next(i for i, v in enumerate(reset) if v)] = 0
                yield (
                    "undo",
                    text,
                    materialize(doc, [Variant(j, 0, 0, 0) for j in reset], 0),
                )
        edits = local(text, doc["id"])
        for k in ("word", "drop"):
            yield prefix + k, text, edits[k]
        _, (a, s) = Packet(0, doc["id"], "new", "ok", "none", text).spans("local")[0]
        yield prefix + "opus", text, text[:a] + rt(s) + text[a + len(s) :]


def study(root, archive, models, ct, mt, work, start, stop):
    graph = load(ct / "rut5-ct2", models / "ru-t5")
    en = Transform("ru-en", ct / "ru-en-ct2", models / "ru-en")
    ru = Transform("en-ru", mt / "en-ru-ct2", models / "en-ru")
    expected = json.loads((RESEARCH / "stress198/models.json").read_bytes())["models"]
    assert (
        en.files == expected["ru-en"]["files"]
        and ru.files == expected["en-ru"]["files"]
    )
    dictionary = {
        row["input"]: row["opus"]
        for row in map(json.loads, (mt / "outputs.jsonl").read_text().splitlines())
    }

    def rt(s):
        key = digest(s)
        if key not in dictionary:
            dictionary[key] = ru(en(s))
        return dictionary[key]

    work.mkdir(parents=True, exist_ok=True)
    file = work / f"edges{start}.jsonl"
    file.touch()
    pairs = {
        v["id"]: v
        for v in json.loads((RESEARCH / "holdout198/results/changes.json").read_bytes())
    }
    data = []
    tick = perf_counter()
    for i in range(start, stop):
        doc = article(root, i)
        cache = table(
            [doc], [archive / f"{i // 5 * 5}.jsonl", archive / f"more{i}.jsonl", file]
        )

        def forward(s):
            if s not in cache:
                cache[s] = graph(s)
                with file.open("a") as f:
                    print(json.dumps([s, cache[s]], ensure_ascii=False), file=f)
            return cache[s]

        dev = i < 10
        x = json.loads(
            (
                RESEARCH
                / "landmark214"
                / ("development.json" if dev else "confirm.json")
            ).read_bytes()
        )[i % 10]
        y = json.loads(
            (
                RESEARCH / "outer217" / ("dev.json" if dev else "confirm.json")
            ).read_bytes()
        )[i % 10]
        assert x["id"] == y["id"] == doc["id"]
        a = next(m for m in x["methods"] if m["mode"] == "cycle" and m["depth"] == 9)[
            "trials"
        ][0]
        b = y["g0"] or {}
        target = draw(doc, 8)
        row = dict(index=i, id=doc["id"], payload=target)
        for tag, path, emit in [
            ("S214", a.get("choices"), int),
            ("S217", b.get("choice"), marker),
        ]:
            reader = Multi(forward, 9, "cycle", emit=emit)

            def read(s):
                return (
                    receive(s, reader, 8, 0)
                    if tag == "S214"
                    else decode(reader.read(s))
                )

            row[tag] = dict(
                original=read(doc["text"]), available=path is not None, results={}
            )
            if path is None:
                continue
            for key, source, text in probes(doc, path, pairs.get(doc["id"]), rt):
                value = read(text)
                if key.endswith("control"):
                    assert value == target
                row[tag]["results"][key] = dict(
                    actual=value,
                    changed=words(source) != words(text),
                    hash=digest(text),
                )
        data.append(row)
        print(i, graph.cache_info().misses, round(perf_counter() - tick), flush=True)
        (work / f"study{start}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = ArgumentParser()
    for k in ("root", "archive", "models", "ct", "mt", "work"):
        p.add_argument(k, type=Path)
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    study(**vars(p.parse_args()))
