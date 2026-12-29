from research.quality_s67.finish import cuts, ends, options


def test_abbreviations_and_initials():
    s='Dr. A. Finch gave 1.25 hours. «В ответе 3,5 м». Last?'
    assert [s[:n] for n in ends(s)]==[s[:s.index(' «')],s[:s.index(' Last')],s]


def test_short_and_trailing_text():
    assert cuts("Question","OK.")==dict.fromkeys(('full','three','finish'),'OK.')
    sample='One. Two. Three. Truncated'
    assert cuts("",sample)['finish']==sample
    assert cuts("",sample)['three']=='One. Two. Three.'


def test_penalty_for_disconnected_name_and_date():
    first="Oceans move because of winds and the movement of water in the ocean basin during storms. "
    second="The result depends on local factors and also on the shore of the basin at this point."
    extra=" In 1724, John led the expedition."
    text=first+second+extra
    choices=list(options("Why do oceans move?",text))
    assert choices[-1].risk==2 and choices[-1].covered==2
    assert cuts("Why do oceans move?",text)['finish']==first+second


def test_new_evidence_can_pay_for_an_extra_sentence():
    base='The river runs through the forest at the foot of the mountain with many nearby towns. It travels past a large field and reaches the village at the end of the road.'
    supported=' The outcome depends on the seasonal rainfall.'
    query='What are the effects of seasonal rainfall?'
    assert cuts(query,base+supported)['finish']==base+supported
    assert cuts(query,base+' It goes on.')['finish']==base


def test_score_tie_shortest_prefix_wins():
    text='In this experiment first take a glass of water to the window and look at the surface. The image of the sky reflected in the water is a lighter shade of blue.'
    extra=' The lake is still.'
    assert cuts('What is a lake?',text+extra)['finish']==text
