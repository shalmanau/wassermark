"""Reproduce S133 on the frozen four-paragraph inputs. No text in metrics."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

from research.meaning_teacher.evaluate import variants
from wassermark.meaning_protocol import read
from wassermark.meaning_sparse import Found
from wassermark.meaning_text import Edit, Encoded, apply

from .rank import Ranker
from .search import select

HERE = Path(__file__).parent


def _digest(data):
    return sha256(data).hexdigest()


def _summary(candidate):
    if not candidate:
        return None
    score = candidate.score
    features = {k: round(v, 4) for k, v in asdict(score).items()}
    return dict(method=candidate.method, cost=round(score.cost, 4), **features)


def verify(path, source, choices, message, method):
    """Check the actual serialized artifact, including every original field."""
    data = json.loads(path.read_text())
    data["edits"] = tuple(Edit(**item) for item in data["edits"])
    packet = Encoded(**data)
    if (not packet.edits or not set(choices).issuperset(packet.edits)
            or apply(source, packet.edits) != packet.text
            or packet.protected != (method == "A")
            or read(packet.text) != Found(message, method, False)):
        raise ValueError(f"invalid packet in {path.name}")
    return packet


def run(work):
    articles = json.loads((work / "test.json").read_text())
    index = json.loads((HERE.parent / "meaning_studio" / "test.json").read_text())
    if len(articles) != 12 or [{k: v for k, v in a.items() if k != "text"} for a in articles] != index:
        raise ValueError("unexpected source index")
    result = []
    output = work / "minimal"
    output.mkdir(exist_ok=True)
    for article in articles:
        name, text = article["id"], article["text"]
        if article["paragraphs"] != 4 or _digest(text.encode()) != article["sha256"]:
            raise ValueError("source changed")
        bankfile = work / "teacher" / (name + ".json")
        raw, bank = variants(work, name, text)
        start = time.monotonic()
        ranker = Ranker(text, bank)
        record = dict(id=name, bank_sha256=_digest(bankfile.read_bytes()), raw=len(raw),
                      accepted=len(bank), prepare_s=round(time.monotonic() - start, 3), trials=[])
        for message in ("h", "да"):
            start = time.monotonic()
            best, baseline, count = select(ranker, message)
            elapsed = time.monotonic() - start
            if baseline and (not best or best.order() > baseline.order()):
                raise ValueError("lost conventional result")
            trial = dict(payload=message, reference=_summary(baseline), chosen=_summary(best),
                         candidates=count, select_s=round(elapsed, 3))
            if best:
                p = best.packet
                packet = Encoded(p.text, p.edits, p.protected, p.width)
                path = output / f"{name}-{message}.json"
                path.write_text(json.dumps(asdict(packet), ensure_ascii=False) + "\n")
                verify(path, text, bank, message, best.method)
                trial["packet_sha256"] = _digest(path.read_bytes())
            record["trials"].append(trial)
            print(name, message, baseline and baseline.method, best and best.method,
                  count, baseline and round(baseline.score.cost, 2), best and round(best.score.cost, 2),
                  round(elapsed, 3), flush=True)
        result.append(record)
    (HERE / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
