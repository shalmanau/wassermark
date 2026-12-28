"""CPU autoregressive inference. Read only vetted, pinned local GGUF weights."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from .live_mark import MarkError

SOURCES = {
    'ar': ('Qwen/Qwen3-0.6B-GGUF', '23749fefcc72300e3a2ad315e1317431b06b590a',
           'Qwen3-0.6B-Q8_0.gguf', '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'),
    'ar4': ('unsloth/Qwen3-4B-Instruct-2507-GGUF', 'a06e946bb6b655725eafa393f4a9745d460374c9',
            'Qwen3-4B-Instruct-2507-Q4_K_M.gguf', '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597'),
}


def prompt(messages, as_list, *, instruct, length='original'):
    english = not re.search('[а-яёА-ЯЁ]', messages[-1]['content'])
    if english:
        task = ('Write exactly 12 short, varied, independent items in English to answer the request. '
                'Any order must be valid. A numbered list, 5 to 9 words per line, no headings or explanations.'
                if as_list else 'Answer directly, concisely and accurately in the language of the question. '
                'Use at most 4 short sentences. Do not invent references.')
    else:
        task = ('Составь ровно 12 самостоятельных и разных пунктов на русском языке по теме запроса. '
                'Порядок произвольный. Пиши нумерованным списком, от 4 до 9 слов в строке. Без вступления, '
                'заголовков, пояснений и заключения.' if as_list else
                'Отвечай на русском языке, ясно и кратко, не более 4 коротких предложений. '
                'Сразу переходи к ответу. Если не знаешь ответ, скажи об этом.')
    if not as_list and length != 'original':
        if english:
            target = ('For an explanation, aim for six to nine substantive sentences. '
                      'Explain the mechanism and use a helpful example when appropriate.')
            task = ('Answer clearly and accurately in the requested language. '+target+
                    ' Respect any explicit format or length in the question. Use connected prose unless asked otherwise. '
                    'Do not pad, repeat yourself or invent facts.')
        else:
            target = ('Если нужно объяснение, дай развёрнутый ответ из шести-девяти содержательных предложений. '
                      'Раскрой причины и приведи уместный пример.')
            task = ('Отвечай ясно и точно по-русски. '+target+
                    ' Если пользователь указал объём или формат, следуй им. По умолчанию пиши связным текстом. '
                    'Избегай повторов, пустых фраз и выдуманных подробностей.')
    chunks = [f'<|im_start|>system\n{task}<|im_end|>\n']
    for i, msg in enumerate(messages):
        role = msg['role']
        content = msg['content'].replace('<|', '< |').replace('|>', '| >')
        if role not in ('user', 'assistant'):
            raise MarkError('Неверная роль в истории диалога.')
        if as_list and i == len(messages) - 1:
            content += ('\nList 12 independent examples. Only a numbered list.' if english else
                        '\nНапиши ровно 12 вариантов. Только нумерованный список на русском.')
        chunks.append(f'<|im_start|>{role}\n{content}<|im_end|>\n')
    chunks.append('<|im_start|>assistant\n')
    if not instruct:
        chunks.append('<think>\n\n</think>\n\n')
    if as_list:
        chunks.append('1. ')
    return ''.join(chunks)


class LiveAR:
    def __init__(self, path, *, model='ar', threads=2):
        from llama_cpp import Llama
        name, digest = SOURCES[model][2:]
        file = Path(path) / name
        with file.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                raise ValueError('Wrong GGUF file')
        self.model = model
        self.llm = Llama(model_path=str(file), n_ctx=2304, n_batch=256, n_threads=threads,
                         n_threads_batch=threads, n_gpu_layers=0, verbose=False)

    def generate(self, messages, *, as_list, seed, progress, cancelled, mark=None, strength=1.35, length="original"):
        limit = 340 if as_list else (482 if length=='detailed' else 218)
        turns = messages[-5:]
        while True:
            text = prompt(turns, as_list, instruct=self.model == 'ar4',length=length)
            if len(self.llm.tokenize(text.encode(), special=True)) + limit + 4 < self.llm.n_ctx():
                break
            if len(turns) <= 2:
                raise MarkError('Этот запрос не помещается в контекст модели. Сократите его.')
            turns = turns[2:]
        if cancelled():
            raise RuntimeError('cancelled')
        temperature = .66 if as_list else .65
        processors = None
        if mark is not None:
            from llama_cpp import LogitsProcessorList
            processors = LogitsProcessorList([mark.llama_processor(temperature, strength)])
        stream = self.llm.create_completion(
            prompt=text, temperature=temperature, logits_processor=processors, top_p=.9, top_k=32, repeat_penalty=1.07,
            seed=seed, max_tokens=limit, stream=True, stop=['<|im_end|>', '<|im_start|>', '\n13.'] if as_list
            else ['<|im_end|>', '<|im_start|>'])
        parts = ['1. ' if as_list else '']
        try:
            for i, event in enumerate(stream):
                if cancelled():
                    raise RuntimeError('cancelled')
                parts.append(event['choices'][0]['text'])
                progress(min(.995, (i+1) / limit), ''.join(parts))
        finally:
            stream.close()
        return ''.join(parts).strip()
