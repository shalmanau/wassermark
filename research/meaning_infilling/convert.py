"""Convert the raw, already-extended SentencePiece vocabulary exactly once."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile


def convert(source,out):
    import ctranslate2
    from sentencepiece import SentencePieceProcessor
    meta=json.loads((source/'span_run.json').read_bytes())
    folder=source/'span'
    with (folder/'model.safetensors').open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=meta['sha256']:
            raise ValueError('incomplete or damaged checkpoint')
    sp=SentencePieceProcessor(model_file=str(folder/'spiece.model'))
    for i in range(100):
        if sp.id_to_piece(len(sp)-1-i)!='▁<extra_id_'+str(i)+'>':
            raise ValueError('input task token IDs changed')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for name in ('config.json','model.safetensors','special_tokens_map.json','spiece.model'):
            (tmp/name).symlink_to((folder/name).resolve())
        config=json.loads((folder/'tokenizer_config.json').read_bytes())
        # The trained model uses native SentencePiece IDs, including 100
        # sentinels. An extra set created by HF would exceed its embeddings.
        config.update(extra_ids=0,additional_special_tokens=[],tokenizer_class='T5Tokenizer')
        (tmp/'tokenizer_config.json').write_text(json.dumps(config))
        job=ctranslate2.converters.TransformersConverter(str(tmp))
        job.convert(str(out),quantization='int8')
    shutil.copyfile(folder/'spiece.model',out/'spiece.model')
    vocab=json.loads((out/'shared_vocabulary.json').read_bytes())
    if len(vocab)!=len(sp) or len(set(vocab))!=len(sp):
        raise ValueError('vocabulary size mismatch')
    print(len(vocab),vocab[-1])


if __name__=='__main__':convert(*map(Path,sys.argv[1:]))
