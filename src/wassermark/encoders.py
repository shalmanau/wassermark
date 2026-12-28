"""Small pinned, model-independent text transforms shared by experiments."""
from pathlib import Path
import time
import numpy as np

MINILM = ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
          "e8f8c211226b894fcb81acc59f3b34ba3efd5f42")
OPUS_DE = ("Helsinki-NLP/opus-mt-en-de", "6183067f769a302e3861815543b9f312c71b0ca4")
OPUS_RU = ("Helsinki-NLP/opus-mt-en-ru", "bb09c99d180016eac6819df3dae68edb1690fdee")


def local_or_pinned(model):
    if isinstance(model, (str, Path)):
        return str(model), {"local_files_only": True}
    name, commit = model
    return name, {"revision": commit}


def batches(texts, batch_size):
    # Sort for padding efficiency; caller scatters back to original positions.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for pos in range(0, len(order), batch_size):
        idx = order[pos:pos + batch_size]
        yield idx, [texts[i] for i in idx]


class MiniEncoder:
    """Mean pooling with the model's 128-token cap, followed by L2 norm."""
    def __init__(self, model=MINILM, device="cpu"):
        from transformers import AutoModel, AutoTokenizer

        name, kwargs = local_or_pinned(model)
        self.tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
        self.net = AutoModel.from_pretrained(name, use_safetensors=True, **kwargs).eval().to(device)
        self.device = device

    def encode(self, texts, batch_size=32):
        import torch
        vectors = np.empty((len(texts), self.net.config.hidden_size), dtype=np.float32)
        with torch.inference_mode():
            for idx, batch in batches(texts, batch_size):
                x = self.tokenizer(batch, truncation=True, max_length=128,
                                   padding=True, return_tensors="pt").to(self.device)
                raw = self.net(**x).last_hidden_state
                mask = x.attention_mask.unsqueeze(-1).float()
                pooled = (raw.float() * mask).sum(1) / mask.sum(1).clamp(min=1)
                vectors[idx] = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
        return vectors


class Translator:
    def __init__(self, model=OPUS_DE, device="cpu", half=False):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        name, kwargs = local_or_pinned(model)
        self.tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
        self.net = AutoModelForSeq2SeqLM.from_pretrained(
            name, weights_only=True, **kwargs).eval().to(device)
        if half:
            self.net.half()
        self.device = device

    def translate(self, texts, batch_size=16, max_new_tokens=96, beams=1):
        import torch
        result = [""] * len(texts)
        with torch.inference_mode():
            for idx, batch in batches(texts, batch_size):
                x = self.tokenizer(batch, truncation=True, max_length=256,
                                   padding=True, return_tensors="pt").to(self.device)
                ids = self.net.generate(**x, do_sample=False, num_beams=beams,
                                        max_new_tokens=max_new_tokens)
                decoded = self.tokenizer.batch_decode(ids, skip_special_tokens=True)
                for i, t in zip(idx, decoded, strict=True):
                    result[i] = t
        return result


def map_unique(texts, transform):
    """Reuse exact duplicates only. Never merge merely similar source units."""
    unique = list(dict.fromkeys(texts))
    positions = {t: i for i, t in enumerate(unique)}
    result = transform(unique)
    return [result[positions[t]] for t in texts]
