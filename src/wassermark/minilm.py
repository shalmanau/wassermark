"""Sentence-by-sentence multilingual MiniLM. The scoring path is fully offline."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile

import numpy as np

MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
REVISION = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
ONNX = 'onnx/model_quint8_avx2.onnx'
TOKENIZER = 'tokenizer.json'
ASSETS = {
    ONNX: '98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f',
    TOKENIZER: '2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8',
}


def _digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify_model(root):
    for name,digest in ASSETS.items():
        path=Path(root)/name
        if _digest(path)!=digest:
            raise ValueError(f'Unexpected model artifact {path}')


def fetch_model(root):
    """Only explicit download, with a pinned repository and file hashes."""
    import requests
    for name,digest in ASSETS.items():
        path=Path(root)/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            if _digest(path)!=digest:
                raise ValueError(f'Existing {path} differs. Choose a new model directory.')
            continue
        url=f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}'
        tmp=None
        try:
            with requests.get(url,timeout=(30,180),stream=True) as resp:
                if not resp.ok:
                    raise RuntimeError(f'Download failed with status {resp.status_code}')
                with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
                    tmp=Path(stream.name)
                    for block in resp.iter_content(2**20):
                        stream.write(block)
            if _digest(tmp)!=digest:
                raise ValueError(f'Downloaded file failed verification: {name}')
            tmp.replace(path)
        except requests.RequestException as exc:
            raise RuntimeError(f'Could not retrieve {name} ({type(exc).__name__})') from None
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    verify_model(root)


class MiniLM:
    """One deterministic mean-pooled, L2-normalized vector per input."""

    def __init__(self, path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path=Path(path)
        verify_model(path)
        onnx,tokenizer=path/ONNX,path/TOKENIZER
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            str(onnx), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def encode(self, text):
        tokens = self.tokenizer.encode(text)
        inputs = {
            "input_ids": np.asarray([tokens.ids], dtype=np.int64),
            "attention_mask": np.asarray([tokens.attention_mask], dtype=np.int64),
            "token_type_ids": np.asarray([tokens.type_ids], dtype=np.int64),
        }
        hidden = self.session.run(["last_hidden_state"], inputs)[0]
        vector = hidden[0].mean(axis=0)
        return vector / np.linalg.norm(vector)
