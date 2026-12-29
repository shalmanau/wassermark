from . import turkish as tr


def test_turkish():
    assert tr.extract("İKİ KIRMIZI DAİRE, üç yeşil kare, 4 mavi üçgen, beş sarı yıldız") == (tuple(range(4)),)*3
    assert tr.extract("bir kareden üçgenlere DÖRT yıldızların kırmızıya") == ((2,), (0,), (1, 2, 3))
    assert tr.extract("two red circles ikiye dördü çemberler halkayı yuvarlağı") == ((0, 2), (), (0, 0, 0))
    assert len(set(tr.LEXICON.values())) == 12

