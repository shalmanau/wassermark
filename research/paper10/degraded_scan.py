"""One fixed digital degradation of each S30-P5 raster, before any keyed reading."""
import argparse
import io
import json
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image, ImageFilter, features

from . import audit, balanced_scan, order_scan


def degrade(raw, i):
    im = Image.fromarray(raw)
    im = im.rotate(1.2 if i % 2 == 0 else -1.2, resample=Image.Resampling.BICUBIC,
                   expand=False, fillcolor=255)
    im = im.resize(tuple(round(d * .6) for d in im.size), Image.Resampling.LANCZOS)
    im = im.filter(ImageFilter.GaussianBlur(radius=.62))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=65)
    with Image.open(io.BytesIO(buf.getvalue())) as out:
        return np.array(out, dtype=np.uint8)


def run(args):
    audit.check_models(args.models)
    records = json.loads(args.input.read_bytes())
    want = {(i, c) for i in range(16) for c in order_scan.CASES}
    data = []
    times = []
    for r in records:
        i, case = r["i"], r["case"]
        want.remove((i, case))
        pdf, _, visible = balanced_scan.document(order_scan.Sample(i, case))
        raw = audit.raster(pdf, 1, 150)
        if (audit.digest(pdf) != r["pdf"] or visible[1] != r["source"]
                or audit.digest(raw.tobytes()) != r["pixels"]):
            raise ValueError(f"Original document mismatch for {i}, {case}")
        pixels = degrade(raw, i)
        row = dict(i=i, case=case, pixels=audit.digest(pixels.tobytes()), shape=list(pixels.shape))
        start = perf_counter()
        try:
            row["ocr"] = audit.recognize(pixels, 90, "rus+eng", args.models)
        except (subprocess.CalledProcessError, UnicodeDecodeError) as err:
            row["skip"] = type(err).__name__
        times.append(perf_counter()-start)
        print(i, case, round(times[-1], 3), flush=True)
        data.append(row)
    if want:
        raise ValueError("Incomplete trial")
    audit.write(args.out, dict(input=audit.digest(args.input.read_bytes()),
                               models=audit.OCR_HASH, dpi=90, pillow=Image.__version__,
                               jpeg=features.version_codec("jpg"), rows=data))
    print("seconds", median(times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
