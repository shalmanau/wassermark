"""Private live functional check. Use only synthetic examples and the local loopback."""
import argparse
import re
from statistics import median

import requests

ITEMS = """Почему днём небо кажется голубым?
Как измерить расстояние до звёзд?
Откуда берутся лунные кратеры?
Из чего состоят кольца Сатурна?
Почему планеты движутся по орбитам?
Чем метеор отличается от метеорита?
Как образуются чёрные дыры?
Почему Марс красный?
Что зажигает новую звезду?
Как нашли первые экзопланеты?
Откуда на Земле появилась вода?
Что вызывает полярное сияние?"""


def retype(raw):
    return '\n'.join(' '.join(re.findall(r'[а-я]+|[a-z]+', s.lower().replace("ё", "е")))
                     for s in raw.splitlines())


def main(port):
    base = f'http://127.0.0.1:{port}/api/'
    with requests.Session() as session:
        session.headers['X-Wassermark'] = '1'
        def post(path, **data):
            r = session.post(base + path, json=data, timeout=30)
            r.raise_for_status()
            return r.json()

        for channel, text, payloads in [
            ('semantic', ITEMS, [*range(16), None]),
            ('words', session.get(base + 'example', timeout=10).json()['text'], [None, 0, 1]),
        ]:
            times = []
            for number in payloads:
                signed = post('mark', channel=channel, text=text, number=number)
                typed = retype(signed['text'])
                if channel == 'semantic':
                    assert sorted(typed.splitlines()) == sorted(retype(text).splitlines())
                assert all(c.isalpha() or c in ' \n' for c in typed)
                for inp in [signed['text'], typed]:
                    found = post('detect', text=inp)
                    assert found['detected'] and found['number'] == number
                    if channel == 'semantic':
                        assert found['exact'] and not found['ambiguous'] and signed['p'] == found['p']
                    times.append(found['ms'])
            print(channel, len(payloads), 'variants, twice each, median server ms', round(median(times), 3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=3000)
    main(**vars(parser.parse_args()))
