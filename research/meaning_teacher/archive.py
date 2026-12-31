"""Package the frozen public S127/S130/S137/S138 inputs. Build and verify use stdlib."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
# The two complete source files also contain the article metadata and original order.
SOURCES = {
    'test.json': '8909850625765cc12522e8e02f47b9a8bf8f4905429728e1984205dd78675c9c',
    'testlong.json': '5898faf9f167316ff5b7b881889c4298c0e6239b3a49b5d70d846abbebf7ea85',
}
NEWS = ('en-6804', 'en-6806', 'en-6813', 'en-6816', 'ru-6839', 'ru-7007', 'ru-7026', 'ru-7066')
# Pin the names and hashes of the 112 data files independently of mutable run reports.
DATA_SHA256 = '170915e54297fdf2830eccb7c8cc353b8035b0ff9635bb7cc00ed7c1ac275428'


def require(valid, label):
    if not valid:
        raise ValueError(f'Input mismatch: {label}')


def digest(data):
    return sha256(data).hexdigest()


def manifest(hashes):
    return ''.join(f'{hashes[name]}  {name}\n' for name in sorted(hashes)).encode('ascii')


def load(path):
    return json.loads(path.read_bytes())


def expected():
    """Only explicit names from the public indices. Never walk the working tree."""
    hashes = dict(SOURCES)
    for split, folder, report, count in [('test', 'teacher', 'result', 12),
                                         ('testlong', 'teacher-long', 'long', 6)]:
        docs = load(RESEARCH / 'meaning_studio' / f'{split}.json')
        trials = load(HERE / f'{report}.json')
        require(len(docs) == len(trials) == count, split)
        for doc, row in zip(docs, trials, strict=True):
            name = doc['id']
            require(re.fullmatch(r'wiki-[0-9]+', name) and row['id'] == name, split)
            hashes[f'{folder}/{name}.json'] = row['input']

    news = RESEARCH / 'meaning_transfer_news'
    answers = load(news / 'results.json')['rows']
    for name, row in zip(NEWS, load(news / 'index.json'), strict=True):
        require(name == f"{row['lang']}-{row['index']}", name)
        hashes[f'news138/{name}.txt'] = row['sha256']
        if name == 'en-6804':
            require(row.get('skipped') and 'rejected' in answers[name], name)
            continue
        hashes[f'requests138/{name}.txt'] = answers[name]['prompt']
        hashes[f'answers138/{name}.json'] = answers[name]['answer']

    rows = load(RESEARCH / 'meaning_copyedit/result.json')['rows']
    for i, row in zip(range(36), rows, strict=True):
        require(i == row['index'] and (i == 7) == (row['outcome'] == 'refused'), i)
        if i != 7:
            hashes[f'proofread/{i:03}.txt'] = row['original']
            hashes[f'proofread-out/{i:03}.txt'] = row['edited']
    require(len(hashes) == 112 and digest(manifest(hashes)) == DATA_SHA256, 'data manifest')
    return hashes


def collect(read):
    hashes = expected()
    files = {}
    for name, frozen in hashes.items():
        data = read(name)
        require(digest(data) == frozen, name)
        files[name] = data
    for name in SOURCES:
        reference = load(RESEARCH / 'meaning_studio' / name)
        for row, meta in zip(json.loads(files[name]), reference, strict=True):
            text = row.pop('text')
            require(row == meta and digest(text.encode()) == meta['sha256'], meta['id'])
    for name in NEWS[1:]:
        prompt = files[f'requests138/{name}.txt'].decode()
        source = files[f'news138/{name}.txt'].decode()
        require(json.loads(prompt.splitlines()[-1]) == {'source': source}, name)
    files['INPUTS.md'] = (HERE / 'INPUTS.md').read_bytes()
    hashes['INPUTS.md'] = digest(files['INPUTS.md'])
    files['SHA256SUMS'] = manifest(hashes)
    return files


def directory(work):
    root = work.resolve(strict=True)

    def read(name):
        p = root / name
        require(not p.parent.is_symlink() and not p.is_symlink() and p.is_file(), name)
        return p.read_bytes()

    return collect(read)


def encode(files):
    """Fixed order, metadata and uncompressed bytes for a reproducible ZIP."""
    buffer = BytesIO()
    with ZipFile(buffer, 'w') as archive:
        for name in sorted(files):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, files[name])
    return buffer.getvalue()


def verify(data):
    with ZipFile(BytesIO(data)) as archive:
        names = sorted([*expected(), 'INPUTS.md', 'SHA256SUMS'])
        require(archive.namelist() == names, 'ZIP member names or order')
        require(all(i.compress_type == 0 and i.file_size < 1_000_000
                    for i in archive.infolist()), 'ZIP encoding or size')
        files = collect(archive.read)
        require(archive.read('INPUTS.md') == files['INPUTS.md'], 'INPUTS.md')
        require(archive.read('SHA256SUMS') == files['SHA256SUMS'], 'SHA256SUMS')
    require(encode(files) == data, 'ZIP metadata or extra bytes')


def proofread(work):
    """Replay the S137 reading and distance checks without constructing packet files."""
    from research.meaning_copyedit.measure import distance, grade, read, words
    from research.meaning_copyedit.prepare import cases

    files = directory(work)
    rows = load(RESEARCH / 'meaning_copyedit/result.json')['rows']
    outcomes = Counter()
    for i, (case, row) in enumerate(zip(cases(work), rows, strict=True)):
        label = f'{i:03}.txt'
        group, msg = case['group'], case['message']
        method = ('E1' if group == 'test' else 'E3') if case['method'] == 'bag' else 'ordinary'
        require((case['name'], group, msg, method) ==
                (row['id'], row['group'], row['expected'], row['method']), label)
        if row['outcome'] == 'refused':
            require(not any((work / d / label).exists() for d in ('proofread', 'proofread-out')),
                    label)
            outcomes['refused'] += 1
            continue
        a, b = [files[f'{folder}/{label}'].decode() for folder in ('proofread', 'proofread-out')]
        x, y = words(a), words(b)
        require(grade(a, msg) == 'exact' and read(a).method == row['source'], label)
        outcome = grade(b, msg)
        require((outcome, len(x), distance(x, y), a.strip() != b.strip()) ==
                (row['outcome'], row['words'], row['distance'], row['changed']), label)
        outcomes[outcome] += 1
    print('S137', dict(outcomes))


def news(work):
    """Replay the seven frozen S138 responses with the local reader, without HTTP."""
    from research.meaning_transfer_news.measure import CASES
    from wassermark.meaning_provider import InvalidInput, Refusal, prompt, proposals, read

    files = directory(work)
    rows = load(RESEARCH / 'meaning_transfer_news/results.json')['rows']
    outcomes = Counter()
    # en-6804 was rejected before the first prompt. Later parsers can accept it.
    for name in NEWS[1:]:
        row = rows[name]
        text = files[f'news138/{name}.txt'].decode()
        require(prompt(text).encode() == files[f'requests138/{name}.txt'], name)
        bank = proposals(text, files[f'answers138/{name}.json'])
        require((bank.total, len(bank.edits)) == (row['total'], row['kept']), name)
        for (msg, n), trial in zip(CASES, row['trials'], strict=True):
            require((msg, n) == (trial['message'], trial['protect_words']), name)
            try:
                packet = bank.write(msg, protect_words=n)
            except (InvalidInput, Refusal) as exc:
                require(not trial['ok'] and trial['reason'] == str(exc), name)
                outcomes['refused'] += 1
                continue
            hit = read(packet.text)
            require(trial['ok'] and digest(packet.text.encode()) == trial['output']
                    and len(packet.edits) == trial['edits'] and hit.message == msg
                    and hit.method == trial['method'] and not hit.corrected, name)
            outcomes['exact'] += 1
    print('S138', dict(outcomes), 'pre-prompt refusal: en-6804')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    pack = modes.add_parser('build')
    pack.add_argument('work', type=Path)
    pack.add_argument('output', type=Path)
    modes.add_parser('verify').add_argument('output', type=Path)
    for name in ('proofread', 'news'):
        modes.add_parser(name).add_argument('work', type=Path)
    args = parser.parse_args()
    if args.mode in ('proofread', 'news'):
        {'proofread': proofread, 'news': news}[args.mode](args.work.resolve(strict=True))
        return
    if args.mode == 'build':
        data = encode(directory(args.work))
        verify(data)
        if not args.output.exists():
            with args.output.open('xb') as stream:
                stream.write(data)
        else:
            require(args.output.read_bytes() == data, 'refusing to overwrite a different archive')
    data = args.output.read_bytes()
    verify(data)
    print(f'{digest(data)}  {args.output}')


if __name__ == '__main__':
    main()
