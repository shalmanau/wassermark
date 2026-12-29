"""One fixed synthetic fixture. No user text input and no network calls."""
from __future__ import annotations

import argparse
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
import time

from wassermark.live_ar import LiveAR, SOURCES
from wassermark.wordcode import words


def facts(text):
    return dict(words=len(words(text)),digits=re.findall(r"\d+",text),
                negation=[w for w in words(text) if w in {"не","ни","никогда","ничего","без"}])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    source=Path(__file__).with_name("fixture.txt").read_text().strip()
    prompt=("<|im_start|>system\nТы редактор. Аккуратно перефразируй русский рассказ. "
            "Сохрани все факты, даты, имена, длину и порядок событий. "
            "Не добавляй ничего от себя. Ответь только текстом нового рассказа от первого лица.<|im_end|>\n"
            f"<|im_start|>user\n{source}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    start=time.monotonic()
    model=LiveAR(args.models,model="ar",threads=1)
    warm=time.monotonic()
    result=model.llm.create_completion(prompt,temperature=.4,top_p=.9,top_k=32,repeat_penalty=1.05,
                                       seed=56001,max_tokens=300,stop=["<|im_end|>","<|im_start|>"])
    finish=time.monotonic()
    item=result["choices"][0]
    target=item["text"].strip()
    ops=SequenceMatcher(None,words(source),words(target),autojunk=False).get_opcodes()
    changed=[op for op in ops if op[0]!="equal"]
    n=len(changed)
    data=dict(input_sha256=sha256(source.encode()).hexdigest(),weights=SOURCES['ar'][3],
              source=facts(source),answer=target,check=facts(target),operations=changed,
              optimistic_bits=n,upper_fraction=min(1.,.001*2**n/65536),
              finish=item["finish_reason"],tokens=result["usage"],
              seconds=dict(load=warm-start,generation=finish-warm),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    args.output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    print(n, data['seconds'], data['rss_kib'])


if __name__=="__main__":
    main()
