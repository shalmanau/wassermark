"""Fixed S49 diagnostic packet built from public S36 prompts."""
import hashlib
import json
from pathlib import Path
from research.word_boundary import workload as ru
from research.word_boundary_en import workload as en

ROOT = Path(__file__).parent
COMPACT = {
    'ru': ('Ответь на русском, точно и понятно. Сразу назови основную причину или результат. '
           'Объясни ход рассуждения, проверь вычисления и существенные оговорки. '
           'Обычно достаточно одного связного абзаца из четырёх-шести предложений. '
           'Не добавляй сомнительных подробностей, выдуманных примеров и повторов.'),
    'en': ('Answer the question accurately in plain English. Lead with the main cause or result. '
           'Explain your reasoning, checking any calculations and relevant qualifications. '
           'One connected paragraph of four to six sentences is usually enough. '
           'Avoid uncertain details, invented examples and repetition.')
}


def jobs():
    for style in ('existing', 'compact'):
        for lang, group in (('ru', ru), ('en', en)):
            for idx, prompt in enumerate(group.QUESTIONS):
                yield dict(id=f'{lang}-{idx+1:02d}-{style}', source=idx, lang=lang, style=style,
                           prompt=prompt, system=group.SYSTEM if style=='existing' else COMPACT[lang],
                           seed=490061+idx+(100 if lang=='en' else 0))


def main():
    data = ROOT / 'questions.jsonl'
    data.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in jobs()))
    for stage in ('ar4','paired'):
        cfg = json.loads((ROOT.parent/'payload_boundary'/'gpu.json').read_bytes())
        cfg['entry'] = 'research/trace_s49/gpu.py'
        cfg['args'][-1] = hashlib.sha256(data.read_bytes()).hexdigest()
        cfg['args'][-2] = '/kaggle/working/profile'
        cfg['args'].append(stage)
        (ROOT/(stage+'.json')).write_text(json.dumps(cfg,indent=2)+'\n')


if __name__ == '__main__':
    main()
