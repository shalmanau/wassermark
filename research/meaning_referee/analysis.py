"""Reconcile the frozen S146 and S140 trials with one shuffled, blind review."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
TEACHER = HERE.parent / 'meaning_teacher'
NUMBER = '036cf7c6aea61b1f'
TASKS = ((4, 'h'), (4, 'да'), (9, 'да'), (9, NUMBER))
SCORES = ('meaning', 'grammar', 'style')
# S140 stores the public status, not the method identifier. See meaning_app.render.
PROFILES = {
    'Готово. Запись допускает замену одного слова. Перечитайте текст.': 'E1',
    'Готово. Запись допускает замену двух слов. Перечитайте текст.': 'E2',
    'Готово. Запись допускает замену трёх слов. Перечитайте текст.': 'E3',
    'Готово. Запись защищена от правки внутри одного предложения. Перечитайте текст.': 'A',
    'Готово. Сообщение проверено, но при замене слова может потеряться. Перечитайте текст.': 'B',
}


def require(ok, label):
    if not ok:
        raise ValueError(f'Несовпадение данных S146 — {label}')


def load(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def order_for(labels):
    order = list(dict.fromkeys(r['code'] for r in labels if r['code']))
    random.Random(88293).shuffle(order)  # blind.generate
    return order


def articles(report):
    """Check all zero-based indices against the frozen article manifest."""
    docs = [d for split in ('test', 'testlong')
            for d in load(HERE.parent / 'meaning_studio' / f'{split}.json')]
    old = [r for r in load(TEACHER / 'web.json') if r['group'] in ('short', 'long')]
    require(len(docs) == len(old) == len(report['rows']) == 18, 'number of articles')
    require(set(report['approved']) == {d['id'] for d in docs}, 'approved articles')
    for doc, a, b in zip(docs, old, report['rows'], strict=True):
        name, paragraphs = doc['id'], doc['paragraphs']
        require(a['id'] == b['name'] == name and a['source'] == doc['sha256'], name)
        require(paragraphs == b['paragraphs'] == {'short': 4, 'long': 9}[a['group']], name)
        indices = report['approved'][name]
        require(all(type(i) is int and 0 <= i < b['total'] for i in indices), name)
        require(indices == sorted(set(indices)) and len(indices) == b['allowed']
                and 0 <= b['valid'] <= b['allowed'], name)
    return old


def banks(work, report):
    for a, b in zip(articles(report), report['rows'], strict=True):
        name = b['name']
        folder = 'teacher' if b['paragraphs'] == 4 else 'teacher-long'
        bank = (work / folder / f'{name}.json').read_bytes()
        require(digest(bank) == a['edits'] and len(json.loads(bank)) == b['total'], name)
        yield name, a, b, bank


def install(files):
    """Never replace a previous run. Check the entire set before creating files."""
    for path, raw in files.items():
        require(not path.parent.is_symlink() and not path.is_symlink(), path)
        require(not path.exists() or path.read_bytes() == raw, path)
    for path, raw in files.items():
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            with path.open('xb') as f:
                f.write(raw)


def restore(work):
    """Restore only the saved choices. The raw proposal files are needed for rebuild."""
    report = load(HERE / 'result.json')
    articles(report)
    work.mkdir(parents=True, exist_ok=True)
    target = work / 'approve146'
    files = {target / f'{name}.json': json.dumps(indices).encode()
             for name, indices in report['approved'].items()}
    install(files)
    print(f'{len(files)} списков в {target}')


def rebuild(work):
    """Run the same proposal writer offline, leaving the published HTTP records intact."""
    from difflib import SequenceMatcher
    from wassermark.meaning_command import write_from_proposals
    from wassermark.meaning_provider import proposals
    from wassermark.meaning_text import CannotWrite

    report, labels = load(HERE / 'result.json'), load(HERE / 'labels.json')
    sources = {d['id']: d['text'] for split in ('test', 'testlong')
               for d in load(work / f'{split}.json')}
    files, pairs = {}, {}
    for name, old, new, bank in banks(work, report):
        source = sources[name]
        require(digest(source) == old['source'], name)
        indices = load(work / 'approve146' / f'{name}.json')
        require(indices == report['approved'][name] and all(type(i) is int for i in indices), name)
        candidates = json.loads(bank)
        selected = json.dumps([candidates[i] for i in indices], ensure_ascii=False).encode()
        require(len(proposals(source, selected).edits) == new['valid'], name)
        for group, row, raw in [('web140', old, bank), ('web146', new, selected)]:
            for t in row['trials']:
                msg = t['message']
                if msg not in ('h', 'да', NUMBER):
                    continue
                try:
                    result = write_from_proposals(source, msg, raw).text
                except CannotWrite as exc:
                    require(not t['ok'] and str(exc) == t['detail'], (name, msg, group))
                    continue
                require(t['ok'] and digest(result) == t.get('sha256', t.get('output')), (name, msg, group))
                files[work / group / f'{name}-{msg}.txt'] = result.encode()
                if (new['paragraphs'], msg) in TASKS:
                    code = digest('fbc146' + name + result)[:10]
                    a, b = source.split(), result.split()
                    changes = [[' '.join(a[i:j]), ' '.join(b[k:l])]
                               for op, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
                               if op != 'equal']
                    pairs[code] = dict(code=code, source=source, result=result, changes=changes)
    order = order_for(labels['labels'])
    data = ''.join(json.dumps(pairs[c], ensure_ascii=False) + '\n' for c in order).encode()
    require(len(files) == 80 and digest(data) == labels['sha256'], 'regenerated inputs')
    files[work / 'review146/inputs.jsonl'] = data
    install(files)


def review(assignment, work):
    """Check ratings order even without the unpublished full texts."""
    with (HERE / 'ratings.tsv').open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f, delimiter='\t')
        require(reader.fieldnames == ['code', *SCORES, 'details'], 'ratings header')
        ratings = {}
        for r in reader:
            c = r['code']
            require(None not in r and c not in ratings and r['details'], c)
            scores = tuple(int(r[k]) for k in SCORES)
            require(all(0 <= v <= 2 for v in scores) and (r['details'] == '—') == (max(scores) == 0), c)
            ratings[c] = scores
    labels = assignment['labels']
    order = order_for(labels)
    require(len(labels) == 72 and len(order) == 68 and list(ratings) == order, 'ratings order')
    full = {}
    if work is not None:
        data = (work / 'review146/inputs.jsonl').read_bytes()
        require(digest(data) == assignment['sha256'], 'review146/inputs.jsonl SHA-256')
        for line, code in zip(data.splitlines(), order, strict=True):
            pair = json.loads(line)
            require(pair['code'] == code, f'inputs order {code}')
            full[code] = pair
    return ratings, full


def replay(text, message, method, single):
    """Use only the finished text for reading. Each replacement starts from that text."""
    from wassermark.meaning_provider import read, Refusal
    from wassermark.meaning_text import WORD_RE

    hit = read(text)
    require(hit.message == message and not hit.corrected and hit.method == method, 'original reading')
    tokens = list(WORD_RE.finditer(text))
    results = []
    for i in (0, len(tokens) // 2, len(tokens) - 1):
        m = tokens[i]
        word = 'случай' if m[0].lower() == 'пример' else 'пример'
        try:
            ok = read(text[:m.start()] + word + text[m.end():]).message == message
        except Refusal:
            ok = False
        results.append(ok)
    require(results == single, 'single word checks')


def observation(t, old_check=None):
    if not t['ok']:
        require(old_check is None, 'check for a refusal')
        return dict(issued=False, method=None, protected=False, single=[])
    method = PROFILES[t['detail']]
    if old_check is not None:
        require(t['sha256'] == old_check['output'], 'S140 control SHA-256')
        single = [q == 'exact' for q in old_check['single']]
    else:
        require(method == t['method'], 'S146 method')
        single = t['single']
    require(len(single) == 3 and all(type(v) is bool for v in single), 'single')
    return dict(issued=True, method=method, protected=method != 'B', single=single)


def reconcile(report, assignment, work, verify):
    ratings, full = review(assignment, work)
    controls = load(TEACHER / 'web_checks.json')
    checks = {(r['id'], r['message']): r for r in controls}
    require(len(checks) == len(controls), 'duplicate web_checks')
    labels = {(r['group'], r['id'], r['message']): r for r in assignment['labels']}
    require(len(labels) == 72, 'duplicate trial')
    pairs, extra = [], []
    for a, b in zip(articles(report), report['rows'], strict=True):
        name, n = b['name'], b['paragraphs']
        left = {t['message']: t for t in a['trials']}
        require([t['message'] for t in b['trials']] == ['h', 'да'] + ([NUMBER] if n == 9 else []), name)
        for t in b['trials']:
            msg = t['message']
            pair = dict(id=name, paragraphs=n, message=msg)
            scored = (n, msg) in TASKS
            for group, test in [('web140', left[msg]), ('web146', t)]:
                control = checks.get((name, msg)) if group == 'web140' else None
                if group == 'web140':
                    require(bool(control) == test['ok'], f'{name} {msg} web_checks')
                item = observation(test, control)
                pair[group] = item
                label = (group, name, msg)
                output = test.get('sha256', test.get('output'))
                c = None
                if scored:
                    link = labels.pop(label)
                    c = link['code']
                    require(link['paragraphs'] == n and (c is not None) == item['issued'], label)
                    score = ratings[c] if c else None
                    item.update(code=c, score=score, clean=bool(c) and not any(score),
                                meaning_ok=bool(c) and score[0] == 0)
                    item['clean_protected'] = item['clean'] and item['protected']
                    item['meaning_protected'] = item['meaning_ok'] and item['protected']
                    if c and full:
                        raw = full[c]
                        require(digest(raw['source']) == a['source'] and digest(raw['result']) == output, c)
                        require(digest('fbc146' + name + raw['result'])[:10] == c, label)
                if verify and item['issued']:
                    text = full[c]['result'] if scored else (work / group / f'{name}-{msg}.txt').read_bytes().decode()
                    require(digest(text) == output, label)
                    replay(text, msg, item['method'], item['single'])
            (pairs if scored else extra).append(pair)
    require(not labels and len(pairs) == 36 and len(extra) == 6, 'unmatched trials')
    return pairs, extra


def sign_test(differences):
    """Two-sided exact binomial sign test on documents, excluding ties."""
    up = sum(x > 0 for x in differences)
    down = sum(x < 0 for x in differences)
    n = up + down
    tail = sum(comb(n, k) for k in range(min(up, down) + 1))
    return dict(better=up, worse=down, tied=len(differences)-n,
                p_two_sided=min(1., 2 * tail / (2 ** n)) if n else None)


def paired(pairs, metric):
    transitions = Counter()
    diffs = Counter()
    for r in pairs:
        a, b = r['web140'][metric], r['web146'][metric]
        transitions['both' if a and b else 'only_S140' if a else 'only_S146' if b else 'neither'] += 1
        diffs[r['id']] += int(b) - int(a)
    return dict(counts={k: transitions[k] for k in ('both', 'only_S140', 'only_S146', 'neither')},
                documents=sign_test(list(diffs.values())), difference_by_article=dict(diffs))


def summarize(pairs, group, scored=True):
    issued = [r[group] for r in pairs if r[group]['issued']]
    single = sum(sum(t['single']) for t in issued)
    methods = Counter(t['method'] for t in issued)
    summary = dict(attempts=len(pairs), issued=len(issued), refused=len(pairs)-len(issued),
                   methods={k: methods[k] for k in PROFILES.values()},
                   protected=sum(t['protected'] for t in issued),
                   single_exact=single, single_trials=3*len(issued),
                   single_opportunities=3*len(pairs),
                   survived_all_three_separate=sum(all(t['single']) for t in issued))
    if scored:
        summary.update(clean=sum(t['clean'] for t in issued),
                       meaning_ok=sum(t['meaning_ok'] for t in issued),
                       clean_protected=sum(t['clean_protected'] for t in issued),
                       clean_survived=sum(t['clean'] and all(t['single']) for t in issued),
                       meaning_protected=sum(t['meaning_protected'] for t in issued),
                       severe=sum(max(t['score']) == 2 for t in issued),
                       comments={key: sum(t['score'][i] > 0 for t in issued) for i, key in enumerate(SCORES)})
    return summary


def compare(pairs, *, pooled=False):
    data = {k: summarize(pairs, k) for k in ('web140', 'web146')}
    if pooled:
        for s in data.values():
            s['method_share_issued'] = {k: round(n / s['issued'], 6) for k, n in s['methods'].items()}
        metrics = ('issued', 'clean', 'meaning_ok', 'protected', 'clean_protected', 'meaning_protected')
        data['paired'] = {k: paired(pairs, k) for k in metrics}
    return data


def aggregate(work=None, verify=False):
    report, labels = load(HERE / 'result.json'), load(HERE / 'labels.json')
    pairs, extra = reconcile(report, labels, work, verify)
    both = [r for r in pairs if r['web140']['issued'] and r['web146']['issued']]
    by_task = []
    for paragraphs, msg in TASKS:
        def subset(rows):
            return [r for r in rows if (r['paragraphs'], r['message']) == (paragraphs, msg)]
        by_task.append(dict(paragraphs=paragraphs, message=msg, all=compare(subset(pairs)),
                            both_issued=compare(subset(both))))
    return dict(inputs_sha256=labels['sha256'], ratings_sha256=digest((HERE / 'ratings.tsv').read_bytes()),
                documents=len(report['rows']), trials=len(labels['labels']),
                unique_pairs=len({r['code'] for r in labels['labels'] if r['code']}),
                proposals={k: sum(row[k] for row in report['rows']) for k in ('total', 'allowed', 'valid')},
                all=compare(pairs, pooled=True), both_issued=compare(both, pooled=True), by_task=by_task,
                long_h_unrated={k: summarize(extra, k, False) for k in ('web140', 'web146')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, nargs='?', help='Verify review146/inputs.jsonl under WORK')
    parser.add_argument('--check', action='store_true', help='Compare with analysis.json without writing')
    parser.add_argument('--replay', action='store_true', help='Repeat direct and single-word reads from WORK')
    parser.add_argument('--restore', action='store_true', help='Only restore WORK/approve146/*.json')
    parser.add_argument('--rebuild', action='store_true', help='Recreate and verify inputs locally, then replay')
    args = parser.parse_args()
    if (args.restore or args.replay or args.rebuild) and not args.work:
        parser.error('WORK required')
    if args.restore:
        if args.check or args.replay or args.rebuild:
            parser.error('--restore is a separate command')
        restore(args.work)
        return
    if args.rebuild:
        rebuild(args.work)
        args.replay = args.check = True
    result = aggregate(args.work, args.replay)
    path = HERE / 'analysis.json'
    data = (json.dumps(result, indent=2, ensure_ascii=False) + '\n').encode()
    if args.check:
        require(path.read_bytes() == data, path)
    else:
        path.write_bytes(data)
    for group in ('web140', 'web146'):
        print(group, result['all'][group])


if __name__ == '__main__':
    main()
