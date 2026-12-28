"""One-off parity check. Use locally inspected Qwen3 assets, never remote code.

The optional upstream reference is pinned by digest and run only for this check.
Production inference uses the installed transformers implementation exclusively.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path
import platform

import torch
import transformers

from wassermark.qwen3 import MASK, Qwen3, SOURCES, SYSTEM, _digest, chat_text

FORWARD_SHA = "624175f036b6552db473e911e5ec57a09d518c7241b11bc375a7b4bf558675ce"
CHAT_SHA = "87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5"
PROMPTS = [
    dict(source=1, prompt="What is the capital of France? Reply with one English word."),
    dict(source=2, prompt="Why does ice float on water? Give one short sentence."),
]


def reference(path):
    if _digest(path) != FORWARD_SHA:
        raise ValueError("Reference differs from the inspected A2D code")
    spec = importlib.util.spec_from_file_location("checked_a2d_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.A2DQwen3Model.forward


@torch.inference_mode()
def check(root, family, template):
    path = root / SOURCES[family][0].split("/")[-1]
    model = Qwen3.load(path)
    config = json.loads((path / "tokenizer_config.json").read_text())
    tok = transformers.Qwen2TokenizerFast(tokenizer_file=str(path / "tokenizer.json"))
    if family == "mdlm":
        if _digest(template) != CHAT_SHA:
            raise ValueError("Unexpected A2D chat template")
        template_text = template.read_text()
    else:
        template_text = config["chat_template"]
    for row in PROMPTS:
        expected = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["prompt"]}],
            chat_template=template_text, tokenize=True, enable_thinking=False, add_generation_prompt=True,
        )
        assert model.tokenizer.encode(chat_text(row["prompt"])).ids == expected
    out = {"tied": model.model.model.embed_tokens.weight is model.model.lm_head.weight,
           "matching_templates": len(PROMPTS)}
    if family == "mdlm":
        ref = reference(path / "modeling_qwen3.py")
        x = torch.tensor([[42, 84, MASK, 32, MASK, 19], [6, 290, MASK, 63, MASK, 5]])
        keep = torch.tensor([[2, 4], [2, 4]])
        h = ref(model.model.model, input_ids=x, use_cache=False).last_hidden_state
        expected = model.model.lm_head(h[:, [2, 4], :])
        got = model.masked_logits(x, torch.ones_like(x, dtype=torch.bool), keep)
        delta = float((expected - got).abs().max())
        matches = int((expected.argmax(-1) == got.argmax(-1)).sum())
        assert delta < 1e-3 and matches == 4
        out.update(masked_logits_max_abs=delta, top1_agree=matches, shape=list(got.shape))
    else:
        ids = model.tokenizer.encode(chat_text(PROMPTS[0]["prompt"])).ids
        x = torch.tensor([ids])
        first = model.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, 0].argmax().item()
        got = model.sample([ids], max_new_tokens=1, temperature=0).ids[0, 0].item()
        assert first == got
        out.update(first_token_agrees=True, first_id=got)
    out["examples"] = list(model.generate(PROMPTS, batch_size=2, max_new_tokens=16, temperature=0))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("template", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                  python=platform.python_version(), device="cpu", dtype="float32", threads=torch.get_num_threads())
    for name in ("ar", "mdlm"):
        print("Checking", name, flush=True)
        result[name] = check(args.root, name, args.template)
        print(result[name], flush=True)
        gc.collect()
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
