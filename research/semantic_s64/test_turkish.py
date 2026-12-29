from . import turkish as tr


def test_turkish():
    assert tr.extract("İKİ KIRMIZI DAİRE, üç yeşil kare, 4 mavi üçgen, beş sarı yıldız") == (tuple(range(4)),)*3
    assert tr.extract("bir kareden üçgenlere DÖRT yıldızların kırmızıya") == ((2,), (0,), (1, 2, 3))
    assert tr.extract("two red circles ikiye dördü çemberler halkayı yuvarlağı") == ((0, 2), (), (0, 0, 0))
    assert len(set(tr.LEXICON.values())) == 12



def test_turkish_snapshot():
    from pathlib import Path
    import json
    folder = Path(__file__).parent/"replay_tr"
    report = tr.summary(folder)
    assert report == json.loads((folder/"scores.json").read_text())
    assert report["counts"]["panel"]["translation"]["correct"] == 2
    assert report["counts"]["panel"]["joint"] == 1
