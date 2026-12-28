"""One-pass ordinary answers with optional 8- or 16-bit Local payloads.

Reading a text requires no model or generation history. For Russian Fast text
the final translation decoder is the writer. It cannot certify the English draft.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
from time import perf_counter

from tokenizers import Tokenizer

from .local_race import LocalRace
from .walsh_local import LocalClasses, WalshLocal, cell

TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def vocabulary(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA:
        raise ValueError("This reader requires the pinned Qwen3-0.6B tokenizer.json")
    return Tokenizer.from_str(raw.decode("utf8"))


class ProseWriter(LocalRace):
    """Expose the same sampling interface for all three message spaces."""

    def __init__(self, tokenizer, key, *, bits=0, value=None, plain=False):
        super().__init__(tokenizer, key)
        if type(bits) is not int or bits not in (0, 8, 16):
            raise ValueError("Choose 0, 8 or 16 bits")
        if (bits and type(value) is not int) or (not bits and value is not None):
            raise ValueError("Provide one integer only for a payload")
        if plain and bits:
            raise ValueError("An unmarked control cannot carry information")
        self.plain = plain
        self.field = (WalshLocal(LocalClasses(tokenizer), key, bits=bits, message=value)
                      if bits else None)

    def uniform(self, address, token_id):
        if self.plain:
            raise ValueError("The plain control must not consult the marking key")
        if self.field is None:
            return super().uniform(address, token_id)
        return self.field.uniform(cell(address, int(token_id)), 0)


def load_model(directory, model="ar4", *, threads=2):
    if model in ("ar", "ar4"):
        from .live_ar import LiveAR
        return LiveAR(directory, model=model, threads=threads)
    if model == "fast":
        import torch
        from .live_diffusion import LiveDiffusion
        torch.set_num_threads(threads)
        return LiveDiffusion(Path(directory) / "Fast_dLLM_v2_1.5B")
    raise ValueError("Select ar, ar4 or fast")


def answer(model, name, writer: ProseWriter, messages, *, seed):
    if not messages or messages[-1].get("role") != "user" or not messages[-1]["content"].strip():
        raise ValueError("A non-empty question is required")
    if name in ("ar", "ar4"):
        from .projected_race import generate_ar
        text, meta = generate_ar(model, writer, messages, seed=seed, bit=None,
                                 mode="plain" if writer.plain else "marked",
                                 length="detailed", incremental=True,
                                 temperature=.75, limit=482)
        meta["stage"] = "autoregressive"
    elif name == "fast":
        start = perf_counter()
        text = model.generate(messages, as_list=False, seed=seed,
                              progress=lambda *_: None, cancelled=lambda: False,
                              temperature=.5, prose=True, length="detailed",
                              race=writer, number=None)
        stage = ("translation" if re.search("[а-яё]", messages[-1]["content"], re.I)
                 else "diffusion")
        meta = {"seconds": perf_counter()-start, "stage": stage, "seed": seed,
                "mode": "plain" if writer.plain else "marked"}
    else:
        raise ValueError("Unknown writer")
    return text, meta
