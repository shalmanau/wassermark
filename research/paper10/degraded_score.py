"""One fixed P5 reading for each degraded image, compared with paired original scans."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from . import audit, align_score, order_scan, ordered, order_score
from wassermark.exercise_reader import CompleteExerciseReader, ExerciseKey
from wassermark.prose_generate import vocabulary, TOKENIZER_SHA
from wassermark.minilm import MiniLM, ASSETS


def score(original, degraded, previous, tokenizer, encoder):
    if (degraded["dpi"] != 90 or degraded["models"] != audit.OCR_HASH
            or previous["tokenizer"] != TOKENIZER_SHA or previous["alpha"] != audit.ALPHA):
        raise ValueError("Unexpected environment")
    base = {(x["i"], x["case"]): x for x in original}
    old = {(x["i"], x["condition"][:-4]): x for x in previous["rows"]
           if x["condition"].endswith("_ocr")}
    want = {(i, c) for i in range(16) for c in order_scan.CASES}
    if set(base) != want or set(old) != want:
        raise ValueError("Wrong baseline inventory")
    rows = []
    summary = {c: {mode: Counter() for mode in ordered.MODES} for c in order_scan.CASES}
    paired = {c: Counter() for c in order_scan.CASES}
    used = None
    for new in degraded["rows"]:
        key = (i, label) = new["i"], new["case"]
        want.remove(key)
        plain = base[key]
        source = audit.words(plain["source"])
        row = dict(i=i, case=label, words=len(source),
                   distance_original=audit.distance(source, audit.words(plain["ocr"])))
        task = order_scan.Sample(i, label)
        if used != i:
            reader = CompleteExerciseReader(tokenizer, ExerciseKey.demo(task.seed))
            used = i
        if "ocr" in new:
            text = " ".join(new["ocr"].split())
            row["distance_degraded"] = audit.distance(source, audit.words(text))
        for mode in ordered.MODES:
            if "ocr" not in new:
                info = {"skip": new["skip"]}
            else:
                try:
                    info = order_score.evaluate(reader, text, mode, encoder)
                except (ArithmeticError, RuntimeError, ValueError) as err:
                    info = {"skip": "detector_error", "error": type(err).__name__}
            info["status"] = align_score.status(info, task, task.value.to_bytes(2, "big"))
            row[mode] = info
            summary[label][mode][info["status"]] += 1
        paired[label][old[key]["order"]["status"] + "_to_" + row["order"]["status"]] += 1
        rows.append(row)
    if want:
        raise ValueError("Missing trials")
    distance = {}
    for kind in ("original", "degraded"):
        items = [r["distance_" + kind] for r in rows if "distance_" + kind in r]
        distance[kind] = dict(n=len(items), total=sum(items), median=median(items) if items else None)
    distance["source_words"] = sum(r["words"] for r in rows)
    return dict(paired=paired, summary=summary, distance=distance, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--source", type=Path, default=Path(__file__).with_name("order.json"))
    p.add_argument("--previous", type=Path, default=Path(__file__).with_name("order_scores.json"))
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raw = json.loads(args.input.read_bytes())
    if raw["input"] != audit.digest(args.source.read_bytes()):
        raise ValueError("Source digest mismatch")
    data = score(json.loads(args.source.read_bytes()), raw, json.loads(args.previous.read_bytes()),
                 vocabulary(args.tokenizer), MiniLM(args.encoder))
    for k in ("paired", "summary", "distance"):
        print(k, data[k])
    audit.write(args.out, dict(tokenizer=TOKENIZER_SHA, alpha=audit.ALPHA, encoder=ASSETS, **data))
