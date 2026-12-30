"""Reproduce the private Qwen3-4B order/meaning pilot on licensed public text."""
import argparse
import hashlib
import json
from pathlib import Path
from scripts.pack_kernel import build

PROMPTS = {
    'ru': [
        'Измени только порядок слов в предложении, чтобы оно по-прежнему звучало естественно. Перенеси обстоятельство в начало, если можно. Сохрани абсолютно все слова в исходных формах и смысл. Не добавляй ничего. Если не получается, повтори предложение. Ответь только предложением.',
        'Напиши естественный вариант этого предложения с другим порядком слов. Попробуй переставить подлежащее, сказуемое или оборот ближе к концу. Сохрани все слова в исходных формах, ничего не добавляй и не теряй. Если нет хорошего варианта, повтори оригинал. Только одно предложение без комментариев.',
        'Ты редактор. Слегка перефразируй это предложение, заменив один-два оборота естественными равнозначными выражениями. Строго сохрани все мысли, имена, даты, числа, оговорки, отрицания и причинные связи. Не добавляй ни одной детали. Выведи одно предложение без пояснений.',
    ],
    'en': [
        'Change only the order of words in this sentence, moving a phrase to the front if appropriate. Preserve every word, its exact inflection and the meaning. If this sounds unnatural, keep the original. Output the sentence only.',
        'Write a natural alternative word order for this sentence, moving a phrase towards the end. Use every word in its original form. Do not change the meaning. If this sounds unnatural, keep the original. Output only the sentence.',
        'As a copy editor, lightly rephrase this sentence by replacing one or two expressions with natural equivalents. Strictly preserve every fact, name, number, condition, negation, opinion and causal relation. Only the sentence, no comments.'
    ],
}

def tasks(docs):
    chosen = [r for lang, n in [('ru', 6), ('en', 3)]
              for r in [d for d in docs if d['lang'] == lang][:n]]
    for r in chosen:
        for i, sentence in enumerate(r['sentences']):
            for j, prompt in enumerate(PROMPTS[r['lang']]):
                yield dict(id=f"{r['id']}/{i}/{j}", input=sentence,
                           instruction=prompt, limit=192)

def pack(corpus, dest, account):
    config = json.loads(Path('research/rewriter4/gpu.json').read_bytes())
    data = dest.parent/'m87-public.jsonl'
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n'
                            for r in tasks(json.loads(corpus.read_bytes()))))
    config['args'][-1] = hashlib.sha256(data.read_bytes()).hexdigest()
    print(config['args'][-1],len(data.read_text().splitlines()))
    build(dest, account, 'wassermark-meaning-order', data={'questions.jsonl':data}, **config)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('corpus', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('account')
    a = p.parse_args()
    pack(a.corpus, a.dest, a.account)
