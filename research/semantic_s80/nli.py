"""Offline, whole-pair bidirectional NLI. Never truncates a claim."""
from __future__ import annotations

import json
from pathlib import Path
from time import process_time

import numpy as np

from .fetch import MODELS, verify


def summarize(forward, backward):
    if set(forward) != set(backward) or set(forward) not in (
        {"entailment", "not_entailment"}, {"entailment", "neutral", "contradiction"}
    ):
        raise ValueError("Unexpected NLI label map")
    return {
        "forward": forward,
        "backward": backward,
        "entailment": min(forward["entailment"], backward["entailment"]),
        "contradiction": max(forward["contradiction"], backward["contradiction"])
        if "contradiction" in forward else None,
    }


class NLI:
    def __init__(self, models, name):
        from tokenizers import Tokenizer
        import onnxruntime as ort

        root = Path(models) / name
        model = MODELS[name]
        for item in model["files"]:
            path = root / Path(item["rfilename"]).name
            if not verify(path, item):
                raise ValueError(f"Unverified NLI asset {path.name}")
            if path.suffix == ".onnx":
                weights = path
        config = json.loads((root / "config.json").read_text())
        self.labels = [config["id2label"][str(i)] for i in range(len(config["id2label"]))]
        self.tokens = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokens.no_truncation()
        self.tokens.enable_padding(pad_id=config["pad_token_id"])
        self.limit = min(512, config["max_position_embeddings"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(weights), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.keys = [v.name for v in self.session.get_inputs()]

    def __call__(self, src, alt):
        if not isinstance(src, str) or not isinstance(alt, str) or not src.strip() or not alt.strip():
            raise ValueError("Need two non-empty sentences")
        # No neighbouring pair may influence the dynamic quantization of this pair.
        rows = self.tokens.encode_batch([(src, alt), (alt, src)])
        if any(len(enc.ids) > self.limit for enc in rows):
            raise ValueError("NLI pair exceeds the context window")
        values = {"input_ids": "ids", "attention_mask": "attention_mask",
                  "token_type_ids": "type_ids"}
        arrays = {key: np.asarray([getattr(enc, values[key]) for enc in rows], dtype=np.int64)
                  for key in self.keys}
        logits = self.session.run(None, arrays)[0].astype(np.float64)
        if logits.shape != (2, len(self.labels)) or not np.isfinite(logits).all():
            raise ValueError("Bad NLI logits")
        unnormalized = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities = unnormalized / unnormalized.sum(axis=1, keepdims=True)
        return summarize(*(dict(zip(self.labels, row.tolist(), strict=True)) for row in probabilities))


def run(models, name, source, output):
    t = process_time()
    model = NLI(models, name)
    loaded = process_time()
    records = json.loads(source.read_text())
    for i, row in enumerate(records, 1):
        row["nli"] = model(row["src"], row["alt"])
        if i % 100 == 0:
            print(name, i, round(process_time() - loaded, 3), flush=True)
    print(name, "load_s", round(loaded - t, 3), "n", len(records),
          "cpu_s", round(process_time() - loaded, 3), flush=True)
    output.write_text(json.dumps(records, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
