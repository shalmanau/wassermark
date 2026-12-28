"""H2c-2: turn a supplied SciQ fact into a short statement, without watermarking.

This runner accepts only the 48-row developmental file and uses rows 24:48.
Save generated rows privately. Review with python -m research.qwen.blind OUT.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import platform
import resource
import time

import torch
import transformers

from research.diffusion.qwen_pilot import checkpoint, contains_reference, repeat3, save, sync
from research.qwen.prepare import normalize
from wassermark.qwen3 import ORDINARY, Qwen3, SOURCES, _digest, chat_text

SYSTEM = ("Turn the science question and its supplied correct answer into one complete English "
          "statement of at most 18 words. Preserve the fact. Output only the statement.")
BLOCK = 8
OPTIONS = {"max_new_tokens": 32, "top_k": 64, "temperature": .3, "stop_at_eos": True}
DIFFUSION = {"block_size": 16, "steps": 32}
SEED = 41017


def read_tune(path):
    meta = json.loads((Path(__file__).parent.parent / "qwen/sources.json").read_text())
    if _digest(path) != meta["files"]["tune"]["sha256"]:
        raise ValueError("Only the pinned Q1 tune file is allowed")
    records = [json.loads(s) for s in path.read_text().splitlines()]
    if len(records) != 48 or len({r["source"] for r in records}) != 48:
        raise ValueError("Expected 48 different source IDs")
    return records[24:48]


def input_text(row):
    return chat_text(f"Question\n{row['prompt']}\n\nCorrect answer\n{row['answer']}", SYSTEM)


def metrics(rows, *, expected=24):
    if len(rows) != expected:
        raise ValueError("Expected one answer for every assigned question")
    repeats, copied, bare, reference, new, over = [], 0, 0, 0, [], 0
    nonempty = ended = visible = computed = 0
    for row in rows:
        n = row["n_tokens"]
        if not 0 <= n <= 32 or len(row["ids"]) != n or any(not 0 <= t < ORDINARY for t in row["ids"]):
            raise ValueError("Invalid visible token sequence")
        words = normalize(row["completion"]).split()
        original = normalize(row["prompt"]+" "+row["answer"]).split()
        extra = (Counter(words)-Counter(original)).total()
        new.append(extra/max(len(words), 1))
        nonempty += bool(words)
        ended += n < 32
        visible += n
        computed += row["computed"]
        repeats.append(repeat3(row["ids"]))
        copied += contains_reference(row["prompt"], row["completion"])
        bare += bool(words) and " ".join(words) == normalize(row["answer"])
        reference += contains_reference(row["answer"], row["completion"])
        over += len(words) > 18
    seconds = sum(r["seconds"] for r in rows)
    repetition = sum(repeats)/len(rows)
    return dict(n=len(rows), nonempty=nonempty, ended=ended, mean_repeat3_bpe=repetition,
                any_repeat3_bpe=sum(x > 0. for x in repeats), answer_present=reference,
                bare_answer=bare, copied_question=copied, over_18_words=over,
                mean_new_word_fraction=sum(new)/len(new), visible_tokens=visible,
                computed_tokens=computed, seconds=seconds, visible_tokens_per_second=visible/seconds,
                computed_tokens_per_second=computed/seconds,
                formal_gate=nonempty*24 >= 22*expected and ended*24 >= 18*expected and repetition <= .10)


@torch.inference_mode()
def generate(net, rows, *, start_offset=24):
    kwargs = {**OPTIONS, **(DIFFUSION if net.family == "mdlm" else {})}
    for i in range(0, len(rows), BLOCK):
        group = rows[i:i+BLOCK]
        seed = SEED + start_offset + i
        sync(net.device)
        t0 = time.perf_counter()
        enc = net.tokenizer.encode_batch([input_text(r) for r in group], add_special_tokens=False)
        out = net.sample([e.ids for e in enc], seed=seed, **kwargs)
        lengths = out.lengths.tolist()
        ids = [row[:n] for row, n in zip(out.ids.tolist(), lengths, strict=True)]
        texts = net.tokenizer.decode_batch(ids, skip_special_tokens=False)
        elapsed = time.perf_counter()-t0
        for source, seq, text in zip(group, ids, texts, strict=True):
            yield dict(**source, completion=text, n_tokens=len(seq), seconds=elapsed/len(group),
                       seed=seed, ids=seq, computed=out.computed, calls=out.steps)


def main(args):
    samples = read_tune(args.data)
    args.out.mkdir(exist_ok=True, parents=True)
    if list(args.out.glob("*.jsonl")):
        raise FileExistsError("Use a new private output directory")
    meta = dict(system=SYSTEM, user_template="Question\n{prompt}\n\nCorrect answer\n{answer}",
                tune_sha256=_digest(args.data), tune_slice=[24, 48], batch=BLOCK, seed_base=SEED,
                options=OPTIONS, diffusion=DIFFUSION, device=args.device,
                threads=torch.get_num_threads(), python=platform.python_version(),
                torch=str(torch.__version__), transformers=transformers.__version__, families={})
    save(args.out / "stats.json", meta)
    for family in ("ar", "mdlm"):
        t0 = time.perf_counter()
        path = checkpoint(args.models, family)
        net = Qwen3.load(path, device=args.device)
        if net.family != family:
            raise ValueError("Model type changed")
        sync(net.device)
        load = time.perf_counter()-t0
        if net.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(net.device)
        print(family, "ready", flush=True)
        rows = []
        output = args.out / f"{family}.jsonl"
        with output.open("x") as stream:
            for src, row in zip(samples, generate(net, samples), strict=True):
                if row["source"] != src["source"]:
                    raise ValueError("Source order changed")
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
                rows.append(row)
                if len(rows) % BLOCK == 0:
                    stream.flush()
                    print(family, len(rows), flush=True)
        stats = metrics(rows)
        stats.update(revision=SOURCES[family][1], dtype=str(net.model.dtype),
                     fetch_and_load_seconds=load, sample_sha256=_digest(output),
                     peak_rss_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if net.device.type == "cuda":
            stats["peak_vram_bytes"] = torch.cuda.max_memory_allocated(net.device)
        meta["families"][family] = stats
        save(args.out / "stats.json", meta)
        print(family, stats, flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu")
    main(p.parse_args())
