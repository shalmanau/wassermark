"""Join the two blind rating blocks to S131, then replay each sender on dev.json.

Run from the repository root with python -m research.meaning_target.quality WORK.
WORK contains dev.json and the two private target-{pilot,more} directories.
"""
from collections import Counter
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

from research.meaning_teacher.evaluate import apply, check, send
from wassermark.meaning_editor import Proposal, sentences
from wassermark.meaning_text import Edit, SEED, estimate
from .analyze import HERE, digest
from .rank import cost

MODES = ('selected', 'soft', 'hard')
FLAGS = ('facts', 'grammar', 'style')
MESSAGE = 'h'


def require(ok, label):
    if not ok:
        raise ValueError(f'S131 integrity check failed: {label}')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def read_ratings(path):
    with path.open(encoding='utf-8', newline='') as stream:
        rows = csv.reader(stream, delimiter='\t')
        require(next(rows) == ['id', *FLAGS, 'note'], 'ratings header')
        ratings = {}
        for code, facts, grammar, style, note in rows:
            values = (facts, grammar, style)
            require(code not in ratings and set(values) <= {'0', '1'}, code)
            flags = tuple(map(int, values))
            require(note.strip() and (note == '—') == all(flags), f'note {code}')
            ratings[code] = flags
    return ratings


def verify_refs(refs, texts):
    """Check original offsets, the complete replacement sentence and its UID."""
    spans = {doc: list(sentences(s)) for doc, s in texts.items()}
    for uid, r in refs.items():
        e = Edit(**r['edit'])
        hits = [at for at, s in spans[r['doc']] if s == r['s']
                and at <= e.start < e.end <= at + len(s)]
        require(len(hits) == 1, f'source {uid}')
        at = hits[0]
        t = r['s'][:e.start-at] + e.text + r['s'][e.end-at:]
        require(t == r['t'] and digest(f"{r['doc']}\n{at}\n{t}")[:16] == uid,
                f'replacement or UID {uid}')


def audit(work, split, texts):
    base = load(HERE / f'{split}.json')
    ranked = load(HERE / f'rank-{split}.json')
    root = work / f'target-{split}'
    private = root / 'rank-private.json'
    public = root / 'rank-review.jsonl'
    obj = load(private)
    refs, subset = obj['refs'], obj['subset']
    require(set(base['docs']) == set(ranked['docs']) == {r['doc'] for r in refs.values()},
            f'documents {split}')
    require(len(refs) == ranked['n'], f'candidate count {split}')
    verify_refs(refs, texts)

    # Reproduce analyze.py's sample, including the original numeric IDs.
    keys = list(refs)
    random.Random(131).shuffle(keys)
    sample = [k for k in keys if refs[k].get('selected')]
    sample += [k for k in keys if not refs[k].get('selected')][:300]
    random.Random(410).shuffle(sample)
    blind = ''.join(json.dumps(dict(id=i, before=refs[k]['s'], after=refs[k]['t']),
                               ensure_ascii=False) + '\n' for i, k in enumerate(sample))
    require(len(sample) == base['size'] and digest(blind) == base['audit'],
            f'original review SHA-256 {split}')

    # rank.py extends the sample with all additional choices, then reorders it.
    chosen = {k for k, r in refs.items() if any(r.get(m) for m in MODES)}
    expected = sorted(set(sample) | chosen)
    random.Random(474).shuffle(expected)
    require(subset == expected and len(subset) == ranked['review'], f'subset {split}')
    require(checksum(public) == ranked['audit'], f'ranked review SHA-256 {split}')
    rows = public.read_text(encoding='utf-8').splitlines()
    codes = {}
    for i, (uid, line) in enumerate(zip(subset, rows, strict=True)):
        code = split[0] + str(i)
        r = refs[uid]
        require(json.loads(line) == dict(id=code, before=r['s'], after=r['t']),
                f'blind pair {code}')
        codes[uid] = code
    record = dict(requests=base['n'], capped=base['capped'],
                  positions=sum(d['positions'] for d in base['docs'].values()),
                  generation_s=round(base['model']['elapsed_s'], 3),
                  peak_bytes=base['model']['peak'], scoring_s=ranked['seconds'],
                  candidates=len(refs), original=len(sample), reviewed=len(codes),
                  selected_union=len(chosen), original_sha256=base['audit'],
                  review_sha256=ranked['audit'], private_sha256=checksum(private))
    return base, ranked, refs, codes, record


def score(keys, labels):
    flags = [labels[k] for k in keys]
    passed = sum(map(all, flags))
    return dict(n=len(flags), **{name: sum(row[i] for row in flags)
                                for i, name in enumerate(FLAGS)},
                approved=passed, any_failure=len(flags)-passed)


def options(local, mode, labels):
    opts = {}
    for k, r in local.items():
        e = Edit(**r['edit'])
        if mode == 'approved' and (k not in labels or not all(labels[k])):
            continue
        if mode in ('soft', 'hard'):
            direct, reverse, fluency = r['scores']
            if mode == 'hard' and (min(direct, reverse) < -3 or fluency < -1):
                continue
            p = Proposal(r['s'], r['t'], e, 0, 'lex', direct=direct,
                         reverse=reverse, fluency=fluency)
            e = replace(e, cost=cost(p))
        require(e not in opts, f'duplicate edit {k}')
        opts[e] = k
    return opts


def replay(text, local, mode, labels, codes, expected):
    opts = options(local, mode, labels)
    edits = list(opts)
    bound = round(estimate(text, edits), 3)
    q = send(text, edits, MESSAGE, SEED)
    keys = [opts[e] for e in q.edits] if q else []
    if mode in MODES:
        # Membership comes from frozen flags. Rounded model scores must reproduce it.
        stored = {k for k, r in local.items() if r.get(mode)}
        require(set(keys) == stored and len(keys) == expected['selected'],
                f'{mode} selected UIDs')
        count, status = ('count', 'success') if mode == 'selected' else ('n', 'written')
        require((len(opts), bound, bool(q)) ==
                (expected[count], expected['bound'], expected[status]), f'{mode} replay')
        if mode == 'selected':
            require(bool(q and q.protected) == expected['protected'], 'protected flag')
    trial = None
    if q:
        require(apply(text, q.edits) == q.text, f'{mode} reconstructed text')
        trial = check(q, MESSAGE, SEED, attacks=True)
        require(not trial['short'], f'{mode} tentative read')
        del trial['read_s']  # avoid nondeterministic wall-clock data
        # The existing check calls these "random"; it always tries first/middle/last.
        trial['fixed_positions'] = trial.pop('random_positions')
    return dict(candidates=len(opts), bound=bound, written=bool(q),
                protected=bool(q and q.protected), edits=score(keys, labels),
                ids=[codes[k] for k in keys], check=trial)


def summarize(rows, ratings):
    ids = [code for row in rows for code in row['ids']]
    written = [row for row in rows if row['written']]
    trials = [row['check'] for row in written]
    changed = Counter()
    for trial in trials:
        changed.update(trial['edited_positions'])
    return dict(documents=len(rows), candidates=sum(r['candidates'] for r in rows),
                written=len(written), abstained=len(rows)-len(written),
                protected=sum(r['protected'] for r in written),
                clean=sum(r['edits']['any_failure'] == 0 for r in written),
                clean_by_criterion={f: sum(r['edits'][f] == r['edits']['n']
                                           for r in written) for f in FLAGS},
                edits=score(ids, ratings),
                retyped=Counter(t['retyped'] for t in trials),
                bare=Counter(t['bare'] for t in trials),
                fixed_positions=Counter(v for t in trials for v in t['fixed_positions']),
                edited_positions=changed)


def run(work):
    data = work / 'dev.json'
    articles = load(data)
    texts = {r['id']: r['text'] for r in articles}
    require(len(texts) == len(articles) == 6, 'six distinct sources')
    path = HERE / 'ratings.tsv'
    ratings = read_ratings(path)
    audits = dict(source_sha256=checksum(data), ratings_sha256=checksum(path))
    refs, codes, docs = {}, {}, {}
    for split in ('pilot', 'more'):
        base, ranked, block, anon, record = audit(work, split, texts)
        require(not (refs.keys() & block.keys() or docs.keys() & base['docs'].keys()),
                'overlapping blocks')
        refs.update(block)
        codes.update(anon)
        record['quality'] = score(anon.values(), ratings)
        audits[split] = record
        for doc, row in base['docs'].items():
            docs[doc] = dict(selected=row, **ranked['docs'][doc])
    require(texts.keys() == docs.keys(), 'source IDs')
    require(list(codes.values()) == list(ratings), 'ratings order and coverage')
    labels = {k: ratings[code] for k, code in codes.items()}
    chosen = {m: {k for k, r in refs.items() if r.get(m)} for m in MODES}
    union = set.union(*chosen.values())
    pairs = {(refs[k]['s'], refs[k]['t']) for k in labels}
    review = dict(candidates=len(refs), unreviewed=len(refs)-len(labels),
                  distinct_sources=len({s for s, _ in pairs}),
                  distinct_pairs=len(pairs), reviewed=score(labels, labels),
                  selected_union=score(union, labels),
                  selected_soft_overlap=score(chosen['selected'] & chosen['soft'], labels))
    modes = (*MODES, 'approved')
    results = {}
    for doc, s in texts.items():
        local = {k: r for k, r in refs.items() if r['doc'] == doc}
        rated = labels.keys() & local.keys()
        row = dict(review=score(rated, labels), unreviewed=len(local)-len(rated))
        for mode in modes:
            row[mode] = replay(s, local, mode, labels, codes, docs[doc].get(mode))
        results[doc] = row
        print(doc, {m: row[m]['edits']['n'] for m in modes}, flush=True)
    totals = {m: summarize([r[m] for r in results.values()], ratings) for m in modes}
    return dict(message=MESSAGE, audit=audits, review=review, modes=totals, docs=results)


if __name__ == '__main__':
    result = run(Path(sys.argv[1]))
    (HERE / 'quality.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n',
                                       encoding='utf-8')
