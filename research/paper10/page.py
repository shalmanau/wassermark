"""Read one complete classroom page from pixels or plain UTF-8. One fixed S30-P2 rule."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .pair import detect
from wassermark.exercise_reader import CompleteExerciseReader,ExerciseKey
from wassermark.prose_generate import vocabulary
from wassermark.text_cli import report


def pixels(path,dpi,models):
    from PIL import Image
    import numpy as np
    from . import audit
    audit.check_models(models)
    with Image.open(path,formats=("PNG","PPM")) as im:
        if im.mode not in ("1","L","RGB"):
            raise ValueError("Use a grayscale or opaque RGB image")
        if im.width*im.height>30_000_000:
            raise ValueError("The study reader accepts up to 30 megapixels")
        raw=np.array(im.convert("L"),dtype=np.uint8)
    return audit.recognize(raw,dpi,"rus+eng",models)


def main(argv=None, *, detector=detect, description=__doc__):
    parser=argparse.ArgumentParser(description=description)
    parser.add_argument("file",nargs="?",default="-",help="Raw text, or an image with --dpi")
    parser.add_argument("--demo-key",type=int,required=True,help="Public study seed")
    parser.add_argument("--tokenizer",type=Path,default=os.environ.get("WM_TOKENIZER"))
    parser.add_argument("--models",type=Path,help="Pinned tessdata_fast directory (images)")
    parser.add_argument("--dpi",type=int,choices=(150,300))
    opts=parser.parse_args(argv)
    if opts.tokenizer is None:
        parser.error("Provide --tokenizer or WM_TOKENIZER for the full reader")
    if (opts.models is None)!=(opts.dpi is None) or (opts.dpi and opts.file=="-"):
        parser.error("Pass both --models and --dpi with a PGM/PNG image filename")
    try:
        if opts.dpi:
            raw=pixels(Path(opts.file),opts.dpi,opts.models)
        else:
            raw=sys.stdin.read() if opts.file=="-" else Path(opts.file).read_text(encoding="utf-8")
        reader=CompleteExerciseReader(vocabulary(opts.tokenizer),ExerciseKey.demo(opts.demo_key))
        task,r=detector(reader," ".join(raw.split()),alpha=.001)
        data=report(r) if r is not None else dict(detected=False,p=1.,reason=task.reason)
        data.update(preprocess=task.reason,rows_before=task.original,rows_after=task.retained)
        print(json.dumps(data,ensure_ascii=False))
    except (ValueError,OSError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
