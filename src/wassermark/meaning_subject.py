"""Experimental Russian subject alternations for a document-local writer (S108).

Only previously expressed names are eligible. Morphological agreement and a
second parse are conservative filters, not a proof of discourse reference.
The reader needs neither these rules nor the optional UDPipe models.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
import re

from .meaning_editor import sentences
from .meaning_mentions import _Document, _RU, _protected, _russian_names
from .meaning_syntax import _TOKEN, _load
from .meaning_text import Edit, words

_SUBJECT = {"nsubj", "nsubj:pass", "csubj", "csubj:pass"}
_SEX = {"он": "masc", "она": "femn", "они": None}
_LETTERS = re.compile(r"[А-ЯЁа-яё]+")
_SPEECH = re.compile(r'^[-—–«„“"]|:\s*[-—–«„“"]|[»”"]\s*[,!?]?\s*[—–]')
_FOCUS = re.compile(r"\b(?:только|лишь|именно|сам|сама|сами|даже|также|тоже|лично|ведь|а|но|ли|бы)\b", re.I)


@dataclass(frozen=True)
class _Actor:
    pronoun: str
    surname: str = ""
    given: str = ""


@dataclass(frozen=True)
class _Owner:
    """The grammatical subject. A None actor terminates the current chain."""
    form: str
    start: int
    end: int
    actor: _Actor | None = None


@dataclass(frozen=True)
class _Clause:
    offset: int
    source: str
    matches: tuple
    tree: tuple
    root: int
    verb: int
    pronoun: str
    owner: _Owner
    protected: bool
    rival: bool
    bridge: bool


def _shape(node):
    if "Number=Plur" in node.feats:
        return "они"
    if "Number=Sing" in node.feats:
        if "Gender=Masc" in node.feats:
            return "он"
        if "Gender=Fem" in node.feats:
            return "она"
    return ""


def _predicate(tree):
    root = next((i for i, t in enumerate(tree) if t.head < 0), -1)
    if root < 0:
        return -1, -1, ""
    verbs = [i for i, t in enumerate(tree)
             if (i == root or t.head == root and t.rel in ("aux", "aux:pass", "cop"))
             and t.pos in ("VERB", "AUX") and "VerbForm=Fin" in t.feats
             and "Tense=Past" in t.feats and "Mood=Ind" in t.feats]
    if len(verbs) != 1:
        return root, -1, ""
    i = verbs[0]
    return root, i, _shape(tree[i])


def _role(doc, word, role, pronoun):
    if pronoun not in ("он", "она") or not _RU.fullmatch(word):
        return False
    return any(role in p.tag and p.tag.gender == _SEX[pronoun] and p.tag.case == "nomn"
               and p.tag.number == "sing" and (p.is_known or role == "Surn")
               for p in doc.parse(word))


def _pair(doc, tree, start, pronoun):
    """Match two or three nominative name parts, anchored by a known given name."""
    if start >= len(tree) or not _role(doc, tree[start].word, "Name", pronoun):
        return None
    j = start+1
    if j < len(tree) and _role(doc, tree[j].word, "Patr", pronoun):
        j += 1
    if (j >= len(tree) or not _role(doc, tree[j].word, "Surn", pronoun)
            or not all(t.pos == "PROPN" and "Case=Nom" in t.feats for t in tree[start:j+1])):
        return None
    return _Actor(pronoun, tree[j].word, tree[start].word), j+1


def _owner(doc, tree, root, verb, pronoun):
    bad = _Owner("other", -1, -1)
    if not pronoun:
        return bad
    subjects = [i for i, t in enumerate(tree) if t.rel in _SUBJECT and t.head in (root, verb)]
    if not subjects:
        # Some parses attach a title to a date instead of the predicate. A
        # complete name immediately before the finite verb may restore the
        # topic, but this sentence itself is never edited on that evidence.
        for j in range(max(0, verb-3), verb):
            pair = _pair(doc, tree, j, pronoun)
            if pair and pair[1] == verb:
                return _Owner("anchor", j, verb, pair[0])
        if any(t.pos in ("NOUN", "PROPN", "PRON") and "Case=Nom" in t.feats
               and (t.head == root or i < verb) for i, t in enumerate(tree) if i != root):
            return bad
        return _Owner("zero", verb, verb, _Actor(pronoun))
    if len(subjects) != 1:
        # A spurious non-agreeing inanimate before a personal pronoun
        # must not erase the topic. This sentence is still ineligible.
        eligible = [i for i in subjects if tree[i].word.lower() == pronoun]
        if (len(eligible) != 1 or any(i not in eligible and
                ("Animacy=Inan" not in tree[i].feats or _shape(tree[i]) == pronoun)
                for i in subjects)):
            return bad
        subjects = eligible
    i = subjects[0]
    t = tree[i]
    if "Case=Nom" not in t.feats or not t.rel.startswith("nsubj"):
        return bad
    if _shape(t) != pronoun:
        if (pronoun == "они" and "Animacy=Anim" in t.feats
                and any(n.head == i and n.rel == "conj" and "Animacy=Anim" in n.feats for n in tree)):
            return _Owner("anchor", i, i+1, _Actor(pronoun))
        return bad
    if t.pos == "PRON" and t.word.lower() == pronoun:
        return _Owner("pronoun", i, i+1, _Actor(pronoun))
    if t.pos == "PROPN":
        pair = _pair(doc, tree, i, pronoun)
        if pair:
            return _Owner("full", i, pair[1], pair[0])
        if _role(doc, t.word, "Surn", pronoun):
            return _Owner("surname", i, i+1, _Actor(pronoun, t.word))
        if _role(doc, t.word, "Name", pronoun):
            return _Owner("anchor", i, i+1, _Actor(pronoun))
    if t.pos == "NOUN" and "Animacy=Anim" in t.feats:
        pair = _pair(doc, tree, i+1, pronoun)
        if pair:
            return _Owner("anchor", i, pair[1], pair[0])
        return _Owner("anchor", i, i+1, _Actor(pronoun))
    return bad


def _rival(doc, tree, owner, root, pronoun):
    for i, t in enumerate(tree):
        if i == root or owner.start <= i < owner.end:
            continue
        if t.rel == "nmod" and "Person=3" in t.feats and owner.start <= t.head < owner.end:
            return True
        if i < owner.start and owner.form in ("anchor", "full", "surname", "pronoun"):
            if t.rel == "nmod" or ("Animacy=Inan" in t.feats and _shape(t) != pronoun):
                continue
        if t.rel in _SUBJECT:
            return True
        # A dative name can be tagged as a place. A passive agent in
        # instrumental singular may be read as a dative plural.
        competitor = (_shape(t) == pronoun and
                      ("Animacy=Anim" in t.feats or "Person=3" in t.feats))
        if (not competitor and pronoun in ("он", "она") and t.pos in ("PROPN", "NOUN")
                and t.rel in ("obj", "iobj", "obl", "obl:agent")):
            competitor = any(p.is_known and p.tag.animacy == "anim" and p.tag.number == "sing"
                             and p.tag.gender == _SEX[pronoun] for p in doc.parse(t.word))
        if (t.pos in ("PROPN", "NOUN", "PRON") and competitor
                and t.rel in ("obj", "iobj", "obl", "nmod", "conj", "obl:agent")):
            if (t.rel in ("obl", "conj") and t.pos == "NOUN" and "Case=Ins" in t.feats
                    and "Voice=Pass" not in tree[root].feats
                    and not any(w.head == i and w.rel == "case" for w in tree)):
                continue
            if (t.rel == "nmod" and "Case=Gen" in t.feats and tree[t.head].head != root
                    and tree[t.head].rel not in _SUBJECT):
                continue
            return True
    return False


def _clause(parser, doc, hidden, offset, source):
    spans = tuple(_TOKEN.finditer(source))
    visible = tuple(m for m in spans if not hidden[offset+m.start()])
    if (len(visible) > 85 or len(source) > 900 or _SPEECH.search(source)
            or any(t in source for t in ("?", "!", "https://", "www."))):
        visible = ()
    tree = parser.parse(tuple(m.group() for m in visible)) if visible else ()
    root, verb, pronoun = _predicate(tree)
    owner = _owner(doc, tree, root, verb, pronoun)
    protected = sum(t.rel in _SUBJECT and t.head in (root, verb) for t in tree) > 1
    if len(visible) != len(spans):
        # Leave every quoted token intact. A noun-only title *after* the
        # verb may be opaque to this edit. Speech and finite clauses may not.
        last = visible[verb].end() if verb >= 0 else len(source)
        protected |= any(
            m.start() < last or any(p.tag.POS in ("VERB", "NPRO") or "Name" in p.tag
                                    or "Surn" in p.tag for p in doc.parse(m.group()))
            for m in spans if hidden[offset+m.start()])
        protected |= not tree
    if pronoun == "они" and owner.form in ("zero", "pronoun"):
        verbs = [p for p in doc.parse(tree[verb].word)
                 if p.is_known and p.tag.POS == "VERB" and p.tag.number == "plur"]
        if (not verbs or any(p.tag.transitivity != "intr" for p in verbs)
                or any(t.rel in ("obj", "iobj") and t.head in (root, verb) for t in tree)):
            protected = True
            if owner.form == "zero":
                owner = _Owner("other", -1, -1)
    rival = _rival(doc, tree, owner, root, pronoun)
    # A short dated locative fragment can continue the topic. It has no
    # finite agreement, so it cannot itself host an insertion.
    bridge = (not protected and 4 <= len(tree) <= 18 and tree[0].pos == "ADP"
              and any(t.word in ("—", "–") for t in tree)
              and sum(t.pos == "ADP" for t in tree) >= 2
              and not any(t.pos in ("VERB", "AUX", "PRON") or t.rel in _SUBJECT
                          or "Animacy=Anim" in t.feats for t in tree))
    return _Clause(offset, source, visible, tree, root, verb, pronoun, owner, protected, rival, bridge)


def _identity(x):
    return x.casefold().replace("ё", "е")


def _ambiguous(clauses, doc):
    owners = defaultdict(set)
    middles = defaultdict(set)
    for c in clauses:
        if c.owner.actor and c.owner.actor.given:
            a = c.owner.actor
            owners[_identity(a.surname)].add(_identity(a.given))
    for pair in _russian_names(doc):
        surname = _identity(pair.last)
        owners[surname].add(_identity(pair.first.normal_form))
        if pair.middle:
            middles[surname].add(_identity(pair.middle))
    return {name for name, entries in owners.items() if len(entries) > 1 or len(middles[name]) > 1}


def _confirmed(clauses, i, known):
    """A fragment starting with an implicit actor needs later third-person evidence."""
    voice = clauses[i].pronoun
    if voice not in ("он", "она"):
        return False
    dated = bool(re.search(r"\b[12]\d{3}\b", clauses[i].source))
    for later in clauses[i+1:i+8]:
        dated |= bool(re.search(r"\b[12]\d{3}\b", later.source))
        if later.bridge:
            continue
        if later.pronoun != voice or later.owner.actor is None:
            return False
        if later.owner.form != "zero":
            if later.owner.form == "pronoun":
                return clauses[i].owner.form == "pronoun" or any(
                    actor.pronoun == voice for actor in known.values())
            return dated and bool(later.owner.actor.given)
    return False


def _slot(c):
    """Return the insertion point before the finite verb (and its negative)."""
    if c.protected or c.owner.form not in ("zero", "pronoun", "surname", "full"):
        return None
    pivot = c.verb
    if pivot < 0:
        return None
    if pivot and c.tree[pivot-1].word.lower() == "не":
        pivot -= 1
    old = c.owner
    if old.form != "zero":
        if old.end > pivot or (old.start != 0 and old.end != pivot):
            return None
        if any(old.start <= t.head < old.end and not old.start <= i < old.end
               and t.pos != "PUNCT" for i, t in enumerate(c.tree)):
            return None
        if not c.source[c.matches[old.end-1].end():c.matches[old.end].start()].isspace():
            return None
        if ((old.start and c.tree[old.start-1].word.lower() == "не")
                or c.tree[old.end].word.lower() == "же"):
            return None
    if any((t.pos == "PRON" and "Person=3" in t.feats and t.rel in ("obj", "iobj"))
           or (i < pivot and "Animacy=Anim" in t.feats and t.rel in ("obl", "obj", "iobj"))
           for i, t in enumerate(c.tree) if i < pivot and not old.start <= i < old.end):
        return None
    if old.form == "zero" and c.pronoun == "они" and c.rival:
        return None
    if (pivot > 14 or not _LETTERS.fullmatch(c.tree[pivot].word)
            or any(t.pos in ("VERB", "AUX") or t.word in (":", ";", "—", "–", ",")
                   for t in c.tree[:pivot])
            or _FOCUS.search(c.source[:c.matches[pivot].start()])):
        return None
    return pivot


def _capital(word, first):
    return (word[:1].upper() if first else word[:1].lower()) + word[1:]


def _compatible(c, parser, pivot, before, added, rendered):
    """The new subject is the only permitted change in the argument structure."""
    old = c.owner
    cut = set(range(old.start, old.end))
    lead = tuple(_TOKEN.findall(rendered))
    tokens = lead + tuple(t.word for t in c.tree[pivot+1:])
    if len(tokens) != len(c.tree) - len(cut) + len(added):
        return False
    start = 0 if before else pivot-len(cut)
    inserted = set(range(start, start+len(added)))
    retained = [i for i in range(len(c.tree)) if i not in cut]
    aligned = [i for i in range(len(tokens)) if i not in inserted]
    mapping = dict(zip(retained, aligned, strict=True))
    mapping[-1] = -1
    if any(c.tree[i].word.lower() != tokens[mapping[i]].lower() for i in retained):
        return False
    trial = parser.parse(tokens)
    root, verb, pronoun = _predicate(trial)
    if root != mapping[c.root] or verb != mapping[c.verb] or pronoun != c.pronoun:
        return False
    def agreement(t):
        return {f for f in t.feats.split("|") if not f.startswith("Aspect=")}

    if (trial[root].lemma != c.tree[c.root].lemma
            or agreement(trial[verb]) != agreement(c.tree[c.verb])):
        return False
    subjects = [i for i, t in enumerate(trial) if t.rel in _SUBJECT and t.head in (root, verb)]
    if not added:
        if subjects:
            return False
    else:
        if len(subjects) != 1 or subjects[0] not in inserted:
            return False
        for i in inserted:
            t = trial[i]
            if ("Case=Nom" not in t.feats or _shape(t) != c.pronoun
                    or (t.pos not in ("PROPN", "PRON")
                        and not (t.pos == "NOUN" and _RU.fullmatch(t.word)))
                    or i != subjects[0] and t.head not in inserted):
                return False
    for i in retained:
        a, b = c.tree[i], trial[mapping[i]]
        if a.pos == "PUNCT":
            continue
        if mapping.get(a.head) == b.head and (
                a.rel == b.rel or {a.rel, b.rel} == {"conj", "parataxis"}):
            continue
        # A capitalised adjective is sometimes labelled as a second
        # direct object. The actual direct object must remain in place.
        if (a.rel == "obj" and a.pos == "PROPN" and b.rel == "amod" and b.pos == "ADJ"
                and trial[b.head].rel == "obj" and trial[b.head].head == mapping.get(a.head)
                and "Case=Acc" in a.feats and "Case=Acc" in b.feats):
            continue
        return False
    return True


def _variants(c, parser, actor, full, paragraph, starts):
    pivot = _slot(c)
    if pivot is None:
        return
    old = c.owner
    present = old.form != "zero"
    if present and not old.start:
        left = c.matches[old.end].start()
    else:
        left = 0
    boundary = old.start if present and old.start else pivot
    prefix = c.source[left:c.matches[boundary].start()]
    if prefix and not prefix[-1].isspace():
        return
    predicate = c.tree[pivot].word
    # In a preposed phrase only common words may be lowercased.
    first = old.end if present and not old.start else 0
    front_possible = bool(prefix and c.tree[first].pos in ("ADP", "NUM")
                          and len(_TOKEN.findall(prefix)) <= 4 and re.search(r"\d", prefix))
    if left and prefix and c.tree[first].pos == "PROPN":
        return
    forms = [(actor.pronoun, 1.15, "pronoun")]
    if present and not paragraph:
        forms.append(("", 1.0, "zero"))
    if actor.surname:
        forms.append((actor.surname, 1.7, "surname"))
        if full and actor.given:
            forms.append((actor.given + " " + actor.surname, 2.7, "full"))
    for surface, price, kind in forms:
        for before in ((False, True) if surface and front_possible else (False,)):
            if (before or not prefix) and surface and surface.split()[0].lower() in starts:
                continue
            if surface:
                who = _capital(surface, True) if before or not prefix else surface
                who += " "
            else:
                who = ""
            phrase = _capital(prefix, not before) if prefix else ""
            start = who + phrase if before else phrase + who
            rendered = start + _capital(predicate, not start)
            # All alternatives include the same lexical pivot. The selector
            # cannot combine a fronted and a medial insertion in one clause.
            a = 0 if before or left else c.matches[boundary].start()
            b = c.matches[pivot].end()
            if c.source[:a] != rendered[:a]:
                continue
            replacement = rendered[a:]
            if not replacement or words(c.source[a:b]) == words(replacement):
                continue
            if not _compatible(c, parser, pivot, before, surface.split(), rendered):
                continue
            cost = price + 1.0*before
            suffix = "_front" if before else ""
            yield Edit(c.offset+a, c.offset+b, replacement, cost, "subject_"+kind+suffix)


def _coordinated(c, parser):
    """One finite continuation sharing its actor with the main clause."""
    if (c.protected or c.pronoun == "они" or c.owner.form == "anchor"
            or any(t.rel in _SUBJECT and t.head not in (c.root, c.verb) for t in c.tree)):
        return
    for j, t in enumerate(c.tree):
        if (j == c.verb or t.rel not in ("conj", "advcl", "parataxis")
                or t.pos != "VERB" or "VerbForm=Fin" not in t.feats
                or "Tense=Past" not in t.feats or _shape(t) != c.pronoun):
            continue
        pivot = j
        if not j:
            if c.owner.form != "zero" or not any(n.word == "," for n in c.tree[:c.verb]):
                continue
        else:
            if c.tree[j-1].word == "не":
                pivot -= 1
            comma = next((i for i in range(pivot-1, c.verb, -1) if c.tree[i].word == ","), None)
            if comma is None or not 1 <= pivot-comma-1 <= 3:
                continue
            link = c.tree[comma+1:pivot]
            if (link[0].rel not in ("cc", "mark", "case") or link[0].word.lower() == "и"
                    or any("Animacy=Anim" in n.feats for n in c.tree[c.verb+1:pivot])):
                continue
        new = [node.word for node in c.tree]
        who = _capital(c.pronoun, not pivot)
        new[pivot] = _capital(new[pivot], False)
        new.insert(pivot, who)
        trial = parser.parse(tuple(new))
        if (not trial or trial[pivot].rel not in _SUBJECT or trial[pivot].head != j+1
                or _shape(trial[pivot]) != c.pronoun or _shape(trial[j+1]) != c.pronoun
                or trial[j+1].lemma != t.lemma):
            continue

        def mapped(old):
            return old + int(old >= pivot)

        if any(n.rel in (_SUBJECT | {"obj", "iobj", "obl", "aux", "aux:pass", "cop"})
               and (trial[mapped(i)].rel != n.rel or trial[mapped(i)].head != mapped(n.head))
               for i, n in enumerate(c.tree)):
            continue
        m = c.matches[pivot]
        yield Edit(c.offset+m.start(), c.offset+m.end(), who + " " + new[pivot+1],
                   2.25, "subject_clause")
        return


def _title(c, parser, actor):
    """Keep title and surname. Only a previously stated given name may go."""
    i = c.owner.end-2
    title = i-1
    if (i <= 0 or c.tree[i].word != actor.given or c.tree[i+1].word != actor.surname
            or c.tree[title].pos != "NOUN" or "Animacy=Anim" not in c.tree[title].feats
            or "Case=Nom" not in c.tree[title].feats or c.tree[i].head != title
            or c.owner.end > c.verb):
        return
    a, b = c.matches[i].start(), c.matches[i+1].end()
    if c.source[a:b] != actor.given + " " + actor.surname:
        return
    trial = parser.parse(tuple(t.word for j, t in enumerate(c.tree) if i != j))
    if _predicate(trial) != (c.root-1, c.verb-1, c.pronoun):
        return
    if (trial[i].head == title and trial[i].rel in ("appos", "flat", "flat:name")
            and _shape(trial[i]) == c.pronoun and "Case=Nom" in trial[i].feats
            and (trial[title].rel == c.tree[title].rel or trial[title].rel in _SUBJECT)):
        yield Edit(c.offset+a, c.offset+b, actor.surname, 1.5, "subject_title")


def _track(clauses, parser, doc):
    text = doc.text
    ambiguous = _ambiguous(clauses, doc)
    active = None
    known = {}
    recent = []
    at, last_full, offset = 0, -1000, 0
    future = [0]*len(clauses)
    upcoming = 1000
    for i in reversed(range(len(clauses))):
        future[i] = upcoming
        c = clauses[i]
        upcoming = 0 if c.owner.actor and c.owner.actor.given else upcoming + len(c.tree)
    for i, c in enumerate(clauses):
        paragraph = "\n" in text[offset:c.offset]
        offset = c.offset+len(c.source)
        at += len(c.tree)
        owner = c.owner
        starts = set.intersection(*recent[-2:]) if len(recent) >= 2 else set()
        initial = {c.tree[0].word.lower()} if c.tree else set()
        recent.append(initial)
        if c.bridge:
            continue
        actor = owner.actor
        if not actor:
            active = None
            continue
        if active and active.pronoun != c.pronoun:
            active = None
        repeated = actor.given and known.get(_identity(actor.surname)) == actor
        if actor.given:
            known[_identity(actor.surname)] = actor
            last_full = at
        if actor.surname:
            label = _identity(actor.surname)
            if label in ambiguous:
                active = None
                continue
            if not actor.given and (prior := known.get(label)) and prior.pronoun == c.pronoun:
                actor = prior
        can_edit = False
        if owner.form in ("zero", "pronoun"):
            if active:
                actor = active
                can_edit = True
            elif (i == 0 or paragraph) and _confirmed(clauses, i, known):
                active = actor
            else:
                continue
        else:
            can_edit = bool(active and actor.surname
                            and _identity(active.surname) == _identity(actor.surname))
            active = actor
        if owner.form == "anchor" and repeated:
            yield from _title(c, parser, actor)
        full = at-last_full >= 55 and future[i] >= 35
        if not can_edit and owner.form == "surname" and actor.given and full:
            # Restore a previously seen spelling, never infer an omitted
            # subject across a break in the discourse chain.
            for e in _variants(c, parser, actor, True, paragraph, starts):
                if e.kind == "subject_full":
                    last_full = at
                    yield e
        if can_edit and (not actor.given or owner.form != "full" or repeated):
            use_name = actor if actor.given else _Actor(actor.pronoun)
            yield from _coordinated(c, parser)
            for edit in _variants(c, parser, use_name, full, paragraph, starts):
                if edit.start == c.offset:
                    initial.add(edit.text.split()[0].lower())
                if edit.kind.startswith("subject_full"):
                    last_full = at
                yield edit
        if c.rival:
            active = None


def _style(text, clauses, edits, mode):
    """Space mentions even if every available insertion is selected."""
    starts = [c.offset for c in clauses]
    original_zero = {j for j, c in enumerate(clauses) if c.owner.form == "zero"}
    possible_zero = set(original_zero)
    names = defaultdict(set)
    for i, c in enumerate(clauses):
        names[i].update(_identity(t.word) for t in c.tree if _RU.fullmatch(t.word))
    for e in edits:
        j = bisect_right(starts, e.start)-1
        c = clauses[j]
        penalty = 0.0
        if e.kind == "subject_pronoun_front":
            penalty = 3.0
        elif e.kind == "subject_clause" and c.owner.form == "pronoun":
            penalty = 1.5
        elif e.kind == "subject_zero":
            nearby = any(a in original_zero for a in range(j-3, j+4))
            run = any({a, a+1, a+2} - {j} <= possible_zero for a in range(j-2, j+1))
            if not nearby or run:
                penalty = 2.5
            else:
                possible_zero.add(j)
        elif (e.kind.startswith(("subject_surname", "subject_full"))
              and not c.owner.actor.surname):
            added = Counter(words(e.text)) - Counter(words(text[e.start:e.end]))
            surname = next(reversed(added))
            if any(name.startswith(surname) for name in names[j-1] | names[j+1]):
                penalty = 3.0
            else:
                names[j].add(surname)
        if not penalty:
            yield e
        elif mode == "cost":
            yield replace(e, cost=e.cost+penalty)


def _subject_edits(text, model_dir, mode):
    if not text or not re.search(r"[а-яёА-ЯЁ]", text):
        return ()
    parser = _load("ru", Path(model_dir).resolve())
    doc = _Document(text)
    hidden, _ = _protected(text)
    clauses = [_clause(parser, doc, hidden, a, s) for a, s in sentences(text)]
    raw = sorted(set(_track(clauses, parser, doc)), key=lambda e: (e.start, e.end, e.cost, e.text))
    if mode == "raw":
        return tuple(raw)
    return tuple(_style(text, clauses, raw, mode))


def subject_edits(text: str, *, model_dir: str | Path) -> tuple[Edit, ...]:
    """Propose subject variants with offsets in the unmodified Russian text."""
    return _subject_edits(text, model_dir, "strict")
