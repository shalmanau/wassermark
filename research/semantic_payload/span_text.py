"""Public motivation and rendering only. Readers do not import the source data."""

REQUEST = (
    "Our team is getting a voice assistant ready for release. Explain why one overall "
    "accuracy score might be misleading. Show how you would test the ten parts of "
    "the service with realistic things people might say."
)


def quote(text):
    return '“'+text.strip().rstrip(' .!?')+'”'


def render(requests):
    bank, card, food, home, road, travel, utility, work, talk, meta = map(quote, requests)
    return (
        'An assistant could score well by handling common requests while missing a rare '
        'one that matters. I would start with two separate calls, '
        f'{bank} and {card}. Before it touches an account I would check what the system '
        'thinks the caller wants and whether it needs permission. '
        f'Then I would try {food} and {home} to see how easily someone could notice '
        'and correct a misunderstanding at home. '
        f'For someone on the move, a mistake on {road} might have a very different cost '
        f'from a mistake on {travel}. I would also compare a routine request like '
        f'{utility} with something a colleague might ask at work, such as {work}. '
        f'Finally I would check how it handles casual conversation like {talk} and '
        f'what it does with {meta} after a relevant exchange. '
        'I would report errors separately for each function and review the consequences '
        'before deciding whether the assistant is ready.'
    )
