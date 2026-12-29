"""Round trips against the private local service, without access to demo keys.

Run from the checkout with "python scripts/check_studio.py --port 3000".
Use --translate to include the local OPUS models. No external requests.
"""
import argparse
from collections import Counter
import re
from statistics import median

import requests


def main(port, translate):
    session = requests.Session()
    session.trust_env = False
    session.headers["X-Wassermark"] = "1"
    base = f"http://127.0.0.1:{port}/api/"

    def get(path):
        result = session.get(base + path, timeout=30)
        result.raise_for_status()
        return result.json()

    def post(path, **data):
        result = session.post(base + path, json=data, timeout=120)
        result.raise_for_status()
        return result.json()

    def read(text, **params):
        return post("detect", text=text, **params)

    def verify(signed, actual):
        assert actual["detected"], actual
        for field in ("bits", "decimal", "hex", "utf8"):
            assert actual[field] == signed[field], (field, actual)

    examples = get("studio-examples")
    elapsed = []
    profiles = ("events", "concert", "picnic", "edit", "order", "daylight",
                "story", "grammar", "pump", "heater", "train")
    for profile in profiles:
        for public in (False, True):
            lang = "en" if profile in ("picnic", "concert") else "ru"
            wide = profile in ("events", "concert", "picnic", "edit")
            raw = "00000000000000ff" if wide else "00ff"
            spec = dict(profile=profile, lang=lang, demo=public, format="hex",
                        value=raw, source=examples.get(profile, ""))
            signed = post("encode", **spec)
            assert signed["hex"] == raw and signed["decimal"] == "255"
            verify(signed, read(signed["text"], kind=signed["reader"]))
            if not public:
                verify(signed, read(signed["text"]))
    print("Profiles round-tripped with private and study keys:", len(profiles))

    for lang in ("ru", "en"):
        for fmt, val in [("only", ""), ("utf8", "парк"), ("decimal", str(2**64 - 1)),
                         ("binary", "0"*64), *(("hex", "00"*(i-1)+"07") for i in range(1, 9))]:
            signed = post("encode", profile="events", lang=lang, format=fmt, value=val)
            if fmt == "only":
                assert signed["bits"] == 0 and signed["decimal"] is None
            if fmt == "decimal":
                assert signed["decimal"] == val and signed["bits"] == 64
            if fmt == "binary":
                assert signed["hex"] == "00"*8 and signed["decimal"] == "0"
            if fmt == "hex":
                assert signed["hex"] == val
            if fmt == "utf8":
                assert signed["utf8"] == val and signed["bits"] == 64
            text = signed["text"]
            parts = text.split(". ")
            reverse = ". ".join([parts[0], *reversed(parts[1:-2]), *parts[-2:]])
            new = "Клиент" if lang == "ru" else "Someone"
            edit = re.sub(r"\w+(?= (?:из|from) )", new, text, count=1)
            assert text != reverse and text != edit
            for line in (text, reverse, edit):
                actual = read(line)
                verify(signed, actual)
                elapsed.append(actual["ms"])
            if translate and fmt == "utf8":
                target = "ru" if lang == "en" else "en"
                changed = post("translate", text=text, target=target)["text"]
                after = read(changed, kind="events")
                print(lang, target, "readback", after.get("utf8") == val)
    print("Order checks, median server ms:", len(elapsed), round(median(elapsed), 2))

    examples = get("archive")
    assert len(examples) == 72
    hits = Counter()
    for example in examples:
        row = get("archive/" + example["id"])
        result = read(row["text"], kind="archive", example=row["id"])
        if result["detected"]:
            hits[row["lang"], row["arm"]] += 1
        for stop in ("stop43", "stop45"):
            if stop in row:
                shortened = read(row[stop], kind="archive", example=row["id"])
                assert shortened["count"] <= result["count"]
    assert hits == Counter({("en", "tracks"): 24, ("ru", "tracks"): 9}), hits
    print("Archive (nominal 1%):", dict(hits))
    trials = get("payloads")
    assert len(trials) == 48
    exact = Counter()
    alarms = Counter()
    for example in trials:
        row = get("payloads/" + example["id"])
        accepted = []
        for field in ("text", "edited"):
            result = read(row[field], kind="payloads", example=row["id"])
            if row["arm"] == "plain":
                if result["detected"]:
                    alarms[field] += 1
            else:
                accepted.append(result["detected"] and result["bits"] == row["bits"]
                                and result["number"] == row["expected"])
        if accepted and all(accepted):
            exact[row["bits"]] += 1
    assert (exact[8], exact[16]) == (5, 2), exact
    assert (alarms["text"], alarms["edited"]) == (0, 1)
    print("S38-G recovered both times, alerts:", dict(exact), dict(alarms))

    for page, field, value in ((1, "decimal", "2026"), (2, "utf8", "парк")):
        result = read(get(f"paper/{page}")["text"], kind="paper")
        assert result["detected"] and result[field] == value
    print("Printed exercises read:", 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--translate", action="store_true")
    main(**vars(parser.parse_args()))
