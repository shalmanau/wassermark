from research.visible_race.stop import endings, pick


def test_minimum_length_and_sentence_count():
    text = " ".join(["word"]*120)
    assert not endings(text+". Two. Three.")
    answer = text+". Two. Three. Four! Five."
    assert endings(answer)==[len(answer)-6,len(answer)]
    short = " ".join(["слово"]*105)+". Два. Три. См. главу четвёртую. Пять."
    assert [short[:k].split()[-1] for k in endings(short)]==["четвёртую.","Пять."]


def test_release_never_shortens_a_certified_full_answer():
    ends = [100,120,190,200]
    counts = {100:100,120:126,190:141,200:148}
    passes = {100:True,120:True,190:True,200:True}
    choice = pick(ends,200,counts,passes)
    assert choice==dict(full=200,last=200,first125=120,rescue=200,early=100)
    passes[200] = False
    assert pick(ends,200,counts,passes)["rescue"]==190
    passes[190] = passes[120] = False
    assert pick(ends,200,counts,passes)["rescue"]==200
    assert pick(ends,200,counts,passes)["early"]==100


def test_undercut_and_empty_boundaries():
    assert set(pick([],0,{0:0},{0:False}).values())=={0}
    assert pick([1],2,{1:100,2:125},{1:True,2:False})["rescue"]==1
    assert pick([1],2,{1:100,2:126},{1:True,2:False})["rescue"]==2
