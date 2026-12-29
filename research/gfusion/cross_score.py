"""D4d. Reconstruct the run, issue blind forms and aggregate only after all grades."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import numpy as np

from research.gfusion import cross, scoring
from research.gfusion.scoring import digest, require
from wassermark.prose_payload import ProsePayload, select
from wassermark.wordcode import words

PROMPTS = [1088,1093,1092,1090,1090,1085]
WIDTHS = [1376,1408,1408,1408,1408,1376]
GROUPS = ('12','34','56')
EDITS = ('sub','forced','ins','del')
RUBRIC = """Вы читаете две группы русских ответов, по восемь на каждый вопрос.
Ответы обезличены, номера вопросов в именах файлов начинаются с 01. Не открывайте
другие документы этого опыта. Оценивайте текст как ответ школьнику.

Дайте четыре двоичные оценки в исходном порядке.
1. Связный естественный русский язык без существенных ошибок и бессвязных повторов.
2. Объяснены целевые признаки из criterion, нет существенной фактической ошибки.
3. Мысль завершена, ответ не оборван.
4. Обычная проза без списка.
Например, 1011 означает существенный недостаток по фактам при остальных трёх зачётах.

Если возможна естественная замена одного слова с сохранением смысла, укажите её
даже при низкой исходной оценке. Old — одно слово ровно с одним вхождением,
new — другое слово в той же грамматической форме. Только буквы, без дефисов.
При отсутствии подходящей замены укажите null для обоих полей. Не подбирайте длину
или разбиение слова. Не исправляйте фактические ошибки таким способом.

Файл ответа — JSON-массив из двух массивов по восемь объектов, как в примере
{"grade":"1011","old":"часто","new":"нередко"}.
При желании добавьте краткую причину в поле note без длинных цитат.
"""


def order():
    rng = np.random.default_rng(55823)
    keys = [(p,a) for p in cross.PROFILES for a in cross.ARMS]
    return [[(i,*keys[j]) for j in rng.permutation(8)] for i in range(6)]


def check_row(row,stamp,expected,tok,qwen):
    i,a,p = expected
    k,seed,b,v = cross.parameters(i,a)
    require(stamp=={x:y for x,y in row.items() if x not in ('ids','text','events')},
            'different row metadata')
    require((row['index'],row['arm'],row['profile'],row['prompt_length'])==(i,a,p,PROMPTS[i])
            and (row['key'],row['seed'],row['bits'],row['payload'])==(k,seed,b,v),
            'prompt or channel mismatch')
    require(0<=row['rival_mass']<=1 and 0<=row['competitive']<=row['computed']-row['off_prefix']
            and row['cooled']==(row['computed']-row['competitive'] if p=='cool' else 0)
            and (a!='plain' or row['raced']==row['aligned']==0),'competition mismatch')
    # Decode original GFusion ID strings, but verify visible reader units in Qwen BPE.
    scoring.verify_trace(row,SimpleNamespace(decode=tok.decode,encode=qwen.encode))


def load(folder,gfusion,qwen):
    tok,prompts = cross.render(gfusion)
    vocab = cross.vocabulary(qwen)
    require(list(map(len,prompts))==PROMPTS,'changed system rendering')
    meta = json.loads((folder/'run.json').read_text())
    require(meta['revision']==cross.SOURCES['revision'] and meta['vocab']==cross.READER
            and meta['questions']==scoring.SHA==digest(scoring.QUESTIONS)
            and meta['reader_sha256']==cross.TOKENIZER_SHA and meta['system']==cross.task()
            and meta['arms']==list(cross.ARMS) and meta['profiles']==list(cross.PROFILES)
            and meta['widths']==WIDTHS and meta['transformers']=='4.57.6'
            and meta['dtype']=='float16','different D4d setup')
    require((meta['gamma'],meta['block'],meta['temperature'],meta['top'],meta['limit'],
             meta['penalty'],meta['cool'],meta['min_rival'])==(.70,32,.75,64,288,1.07,.45,.10)
            and [s['name'] for s in meta['shards']]==sorted(cross.SOURCES['bytes'])
            and sum(s['tensors'] for s in meta['shards'])==5113,'incorrect model or schedule')
    require(len(meta['rows'])==48,'incomplete run, retain partial files only')
    rows = {}
    for expected,stamp in zip(cross.jobs(),meta['rows'],strict=True):
        i,a,p = expected
        row = json.loads((folder/f'{i}-{p}-{a}.json').read_text())
        check_row(row,stamp,expected,tok,vocab)
        rows[i,p,a] = row
    questions = json.loads(scoring.QUESTIONS.read_text())['questions']
    return meta,rows,questions,vocab


def packet(rows,questions,folder,*,check_only=False):
    """Sole bridge from generated outputs to graders. Exact inputs checked at scoring."""
    if not check_only:
        folder.mkdir(exist_ok=True,parents=True)
        (folder/'RUBRIC.md').write_text(RUBRIC)
    digests = []
    for i,keys in enumerate(order()):
        path = folder/f'{i+1:02}.json'
        data = dict(questions[i],candidates=[rows[k]['text'] for k in keys])
        if check_only:
            require(json.loads(path.read_text())==data,'blind text changed')
        else:
            path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        digests.append(digest(path))
    return digests


def change(text,old,new):
    if old is None and new is None:
        return None
    require(all(isinstance(t,str) and t.isalpha() and len(words(t))==1 for t in (old,new)),
            'a single word is required on each side')
    source,target = words(old)[0],words(new)[0]
    terms = words(text)
    require(source!=target and terms.count(source)==1,'ambiguous or identical word')
    terms[terms.index(source)] = target
    return ' '.join(terms)


def grades(folder,rows):
    result,proof = {},{}
    for block,code in enumerate(GROUPS):
        path = folder/f'ratings-{code}.json'
        ratings = json.loads(path.read_text())
        proof[code] = digest(path)
        require(len(ratings)==2,'two questions per rater')
        for q,panel in enumerate(ratings):
            i = 2*block+q
            require(len(panel)==8,'eight answers per question')
            for j,(k,g) in enumerate(zip(order()[i],panel,strict=True)):
                try:
                    score = g['grade']
                    require(isinstance(score,str) and len(score)==4 and set(score)<=set('01'),
                            'four binary grades required')
                    edit = change(rows[k]['text'],g['old'],g['new'])
                except (KeyError,ValueError) as e:
                    raise ValueError(f'Check blind form {i+1}.{j+1}: {e}') from None
                result[k] = (score,edit)
    return result,proof


def outcome(candidates,row,alpha):
    d = select(candidates,alpha=alpha)
    if not d.detected:
        return 'refusal'
    if row['arm']=='plain':
        return 'false'
    if d.bits!=row['bits']:
        return 'wrong_width'
    return 'correct' if row['payload']==d.value else 'wrong_number'


def count_reading(c,decision,original,strict):
    c.update({'n':1,decision:1,'started':int(original=='correct'),
              'retained':int(original==decision=='correct'),
              'strict_correct':int(strict and decision=='correct')})


def trial(row,grade,edit,reader):
    views = list(scoring.variants(row['text'],reader.local))
    require(len(views)==22 and views[0][0]=='clean','incomplete edits')
    changed = False
    if edit is not None:
        changed = len(reader.local.ids(edit))!=row['units']
        views.append(('editor',edit))
    result = {str(a):{} for a in scoring.LEVELS}
    guessed = {}
    for tag,version in views:
        view = tag.split('_')[0]
        tic = time.process_time_ns()
        candidates = reader.candidates(version)
        if view=='clean':
            initial = candidates
            elapsed = (time.process_time_ns()-tic)/1.e6
        if view=='typed':
            require(initial==candidates,'different result after retyping')
        b = row['bits']
        if b:
            d = candidates[b]
            errors = (d.guess^row['payload']).bit_count()
            guessed.setdefault(view,Counter()).update({'n':1,'exact':int(errors==0),
                'bits':b,'errors':errors,'tied':int(d.tied>1),'absent':int(d.units==0)})
        for alpha in scoring.LEVELS:
            now = outcome(candidates,row,alpha)
            start = outcome(initial,row,alpha)
            hits = result[str(alpha)].setdefault(view,Counter())
            count_reading(hits,now,start,grade=='1111')
    return dict(levels=result,guessed=guessed,ms=elapsed,editor_bpe=changed)


def gate(metrics):
    clean = metrics['clean']
    def ok(c):
        return not any(c.get(k,0) for k in ('wrong_width','wrong_number','false'))
    return (clean.get('strict_correct',0)>=4 and ok(clean) and
            all(ok(metrics[e]) and metrics[e]['started']>0 and
                5*metrics[e]['retained']>=4*metrics[e]['started'] for e in EDITS))


def costs(rows):
    items = ('length','computed','calls','prefill','commits','eos','incomplete_utf8',
             'simultaneous','ready_before','ready','off_prefix','units','raced','aligned',
             'seconds','sampled_s','competitive','cooled')
    c = {k:sum(r[k] for r in rows) for k in items}
    c.update(peak_bytes=[max(r['devices'][d]['peak_allocated'] for r in rows) for d in (0,1)],
             entropy=sum(r['entropy']*r['computed'] for r in rows)/c['computed'],
             rival_mass=sum(r['rival_mass']*r['computed'] for r in rows)/c['computed'],
             all_calls=c['calls']+c['prefill']+c['commits'],
             bpe_per_call=c['length']/c['calls'],hidden_or_eos=c['computed']-c['length'])
    return c


def arm_summary(group,ratings,qwen):
    levels = {str(a):{} for a in scoring.LEVELS}
    guesses,elapsed = {},[]
    g = Counter()
    for r,(grade,edit) in zip(group,ratings,strict=True):
        result = trial(r,grade,edit,ProsePayload(qwen,cross.native.secret(r['key'])))
        elapsed.append(result['ms'])
        for a,data in result['levels'].items():
            for view,c in data.items():
                levels[a].setdefault(view,Counter()).update(c)
        for view,c in result['guessed'].items():
            guesses.setdefault(view,Counter()).update(c)
        g.update({'natural':int(grade[0]),'factual':int(grade[1]),'complete':int(grade[2]),
                  'prose':int(grade[3]),'strict':int(grade=='1111'),'words':len(words(r['text'])),
                  'editor':int(edit is not None),'changed_bpe':int(result['editor_bpe'])})
    passed = gate(levels['0.01']) if group[0]['arm']!='plain' else None
    return dict(costs=costs(group),quality=g,levels=levels,guesses=guesses,
                candidate_ms=statistics.median(elapsed),gate=passed)


def summarize(rows,ratings,qwen):
    groups,totals = {},{}
    for p in cross.PROFILES:
        group = groups[p] = {}
        for a in cross.ARMS:
            keys = [(i,p,a) for i in range(6)]
            group[a] = arm_summary([rows[k] for k in keys],[ratings[k] for k in keys],qwen)
        totals[p] = dict(strict=sum(g['quality']['strict'] for g in group.values()),
                         read=sum(g['levels']['0.01']['clean']['correct'] for g in group.values()),
                         joint=sum(g['levels']['0.01']['clean']['strict_correct'] for g in group.values()))
    cool = (totals['cool']['strict']>=totals['fixed']['strict']+4 and
            totals['cool']['read']>=totals['fixed']['read'])
    return dict(groups=groups,totals=totals,improved=cool,costs=costs(list(rows.values())))


def run(folder,gfusion,qwen,ballots,out=None):
    stats,rows,questions,tok = load(folder,gfusion,qwen)
    packet_hash = packet(rows,questions,ballots,check_only=out is not None)
    if out is None:
        print('48 answers verified, six packets prepared')
        return
    evaluations,proof = grades(ballots,rows)
    result = summarize(rows,evaluations,tok)
    result.update(run_sha256=digest(folder/'run.json'),packets=packet_hash,grades=proof,
                  meta={k:v for k,v in stats.items() if k not in ('rows','system','shards')})
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['totals'],result['improved'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('folder','gfusion','qwen','ballots'):
        p.add_argument(name,type=Path)
    p.add_argument('--out',type=Path)
    run(**vars(p.parse_args()))
