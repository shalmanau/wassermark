"""Diagnostic local ruT5 scoring of swaps; no weight or text publication."""

from pathlib import Path
import sys
import json
from time import perf_counter
from wassermark.meaning_text import WORD_RE


def excerpts(row, radius=5):
    _, off, a, b, _, s, t, _ = row
    left = list(WORD_RE.finditer(s[: a - off]))
    right = list(WORD_RE.finditer(s[b - off :]))
    start = left[-radius].start() if len(left) > radius else 0
    stop = b - off + right[radius - 1].end() if len(right) > radius else len(s)
    return s[start:stop], t[start : stop + len(t) - len(s)]


def score(folder, examples, out):
    import ctranslate2
    from sentencepiece import SentencePieceProcessor

    tok = SentencePieceProcessor(model_file=str(folder / "spiece.model"))
    net = ctranslate2.Translator(str(folder / "rut5-ct2"), compute_type="int8", intra_threads=1)
    rows = list(map(json.loads, examples.read_text().splitlines()))
    groups = []
    for i, r in enumerate(rows):
        x, y = tok.encode(list(excerpts(r)), out_type=str)
        groups.append((max(len(x), len(y)), i, x, y))
    groups.sort()
    tic = perf_counter()
    with out.open("w") as stream:
        for j in range(0, len(groups), 8):
            part = groups[j : j + 8]
            src = []
            dst = []
            for _, _, x, y in part:
                src.extend([x + ["</s>"], x + ["</s>"], y + ["</s>"], y + ["</s>"]])
                dst.extend([x, y, x, y])
            scores = net.score_batch(src, dst, max_input_length=0)
            for k, (_, i, x, y) in enumerate(part):
                xx, xy, yx, yy = [sum(s.log_probs) for s in scores[k * 4 : k * 4 + 4]]
                print(json.dumps([i, xx, xy, yx, yy]), file=stream)
            if j % 80 == 0:
                stream.flush()
                print(j, round(perf_counter() - tic, 2), flush=True)


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
