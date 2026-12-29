"""One text-only reader, nine writing profiles and a separate one-word audit. No model or network on read."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import sys
import time

from .combined import CombinedKey, CombinedReader, write_order
from .joint_reader import JointKey, FORMAT
from .relation_reader import ThemedReader
from .event_reader import UniversalKey, UniversalReader, FORMAT as EVENT_FORMAT
from .daylight_reader import CautiousReader, DaylightKey, FORMAT as DAYLIGHT_FORMAT
from .exercise_reader import CompleteExerciseReader, ExerciseKey, FORMAT as EXERCISE_FORMAT
from . import entities
from .paired_examples import DOMAINS, select
from .prose_generate import answer, load_model, ProseWriter, vocabulary
from .prose_cli import result_dict
from .word_payload import Pair


def read_text(file):
    return sys.stdin.read() if file == "-" else Path(file).read_text(encoding="utf-8")


def read_parts(file):
    rows = json.loads(read_text(file))
    if (not isinstance(rows,list) or not rows or
            not all(isinstance(s,list) and s for s in rows)):
        raise ValueError("Provide one nonempty JSON array per sentence")
    def fragment(item):
        if isinstance(item,str):
            return item
        if isinstance(item,list) and len(item)==2 and all(isinstance(s,str) for s in item):
            return Pair(*item)
        raise ValueError("Expected fixed phrases or pairs of alternatives")
    return [[fragment(x) for x in s] for s in rows]


def example(domain, lang, steps):
    """Factual illustration only. The arithmetic is computed, not sampled."""
    (a,b,c),(x,y,z) = [domain.values(j) for j in steps]
    total = c+z
    if lang == "ru":
        if domain.name == "train":
            return (f"Представим поездку на поезде. Первые {b} с поезд шёл со скоростью {a} м/с "
                    f"и преодолел {c} м. Затем он двигался со скоростью {x} м/с и за {y} с "
                    f"прошёл ещё {z} м. Сложив длины двух участков, получаем весь путь в {total} м.")
        if domain.name == "pump":
            return (f"Предположим, что насос качает воду с расходом {a} л/мин. За {b} мин он "
                    f"перекачает {c} л. Если следующие {y} мин он будет работать с расходом "
                    f"{x} л/мин, то добавит ещё {z} л. Всего получится {total} л воды.")
        return (f"Допустим, нагреватель работал с мощностью {a} Вт в течение {b} ч. За это "
                f"время он израсходовал {c} Вт·ч. Следующие {y} ч при мощности {x} Вт "
                f"добавили ещё {z} Вт·ч. Суммарный расход энергии составил {total} Вт·ч.")
    if domain.name=="train":
        return (f"Imagine a train traveling at {a} m/s for {b} seconds. It covers {c} meters. "
                f"On the next leg, it travels at {x} m/s for {y} seconds, covering {z} meters. "
                f"Adding the lengths gives a total distance of {total} meters.")
    if domain.name=="pump":
        return (f"Suppose a pump delivers {a} L/min for {b} minutes. It moves {c} liters of water. "
                f"It then runs for {y} minutes at {x} L/min, moving another {z} liters. "
                f"The total volume delivered is {total} liters.")
    return (f"Consider a heater drawing {a} W for {b} hours. It uses {c} Wh of energy. "
            f"Running at {x} W for another {y} hours adds {z} Wh. "
            f"The total energy used is {total} Wh.")


def key_material(args):
    if args.key_file is None:
        return ExerciseKey.demo(args.demo_key)
    if args.key_file.stat().st_mode & 0o077:
        raise PermissionError("Keep the key file private (chmod 600)")
    raw = args.key_file.read_bytes()
    if raw.startswith(EXERCISE_FORMAT):
        return ExerciseKey.from_bytes(raw)
    if raw.startswith(DAYLIGHT_FORMAT):
        return DaylightKey.from_bytes(raw)
    if raw.startswith(EVENT_FORMAT):
        return UniversalKey.from_bytes(raw)
    return JointKey.from_bytes(raw) if raw.startswith(FORMAT) else CombinedKey.from_bytes(raw)


def payload(args):
    n = args.bits
    if args.message is not None:
        raw = args.message.encode()
        if n is not None or not args.message.isprintable() or not 1<=len(raw)<=8:
            raise ValueError("Use 1 through 8 printable UTF-8 bytes without --bits")
        value = int.from_bytes(raw,"big")
        n = len(raw)*8
    elif args.value is not None:
        value = args.value
        widths = range(8,65,8) if args.action=="events" else (8,16,32,64)
        n = n or next((b for b in widths if value < 1<<b),64)
        if not 0 <= value < 1<<n:
            raise ValueError("Number outside the selected range")
    else:
        if n is not None:
            raise ValueError("--bits requires --value")
        return 0,None
    if args.action not in ("edit","game","events") and n > 16:
        raise ValueError("Use events, edit or game to send more than two bytes")
    return n,value


def generate(args,key,reader,tok):
    bits,value = payload(args)
    if args.action == "example":
        d = next(i for i,s in enumerate(DOMAINS) if s.name == args.domain)
        text = example(DOMAINS[d],args.lang,select(d,key.examples,bits,value))
        stage = "worked example"
    elif args.action == "story":
        if not isinstance(key, JointKey):
            raise ValueError("This legacy key predates stories. Generate a new key in a different file.")
        facts = entities.select(key.entities,bits,value)
        text = entities.story(facts,args.lang)
        stage = "fictional orders"
    elif args.action == "grammar":
        if not isinstance(key, ExerciseKey):
            raise ValueError("Grammar requires an R10 key. Keep the old file and generate a new one.")
        rng = None
        if args.key_file is None:
            import numpy as np
            rng = np.random.default_rng([634963, args.demo_key, bits, value or 0])
        text = reader.grammar.write(bits,value,lang=args.lang,rng=rng)
        if text is None:
            raise ValueError("No compatible sentence for this key and payload. Nothing was marked.")
        stage = "fictional grammar exercise"
    elif args.action == "daylight":
        if not isinstance(key, DaylightKey):
            raise ValueError("Daylight requires an R9 or newer key. Keep the old file and generate a new one.")
        text = reader.cities.write(bits,value,lang=args.lang)
        stage = "daylight examples"
    elif args.action == "events":
        if not isinstance(key, UniversalKey):
            raise ValueError("Events require an R8 or newer key. Keep the old file and generate a new one.")
        raw = value.to_bytes(bits//8,"big") if bits else None
        text = reader.events.write(raw,lang=args.lang)
        stage = "linked fictional events"
    elif args.action == "game":
        if not isinstance(key, JointKey):
            raise ValueError("This legacy key predates games. Generate a new key in a different file.")
        raw = value.to_bytes(bits//8,"big") if bits else None
        text = reader.game.encode(raw,animals=8 if bits<=32 else 10,theme=args.theme)
        stage = "picture game"
    elif args.action == "order":
        rows = [s for s in read_text(args.file).splitlines() if s.strip()]
        text = "\n".join(write_order(key,rows,bits=bits,value=value))
        stage = "free order"
    elif args.action == "edit":
        raw = value.to_bytes(bits//8,"big") if bits else None
        made = reader.editorial.encode(read_parts(args.file),raw)
        if made is None:
            raise ValueError("Insufficient independent choices for this message with this key")
        text = made.text
        stage = "approved edits"
    else:
        if args.threads<1 or not args.prompt.strip():
            raise ValueError("A positive thread count and a nonempty prompt are required")
        writer = ProseWriter(tok,key.prose,bits=bits,value=value)
        seed = args.seed if args.seed is not None else secrets.randbits(32)
        model = load_model(args.models,args.model,threads=args.threads)
        text,meta = answer(model,args.model,writer,[{"role":"user","content":args.prompt}],seed=seed)
        stage = meta["stage"]
    decision = reader.detect(text,alpha=args.alpha)
    status = {"stage":stage,"confirmed":decision.detected and
              (decision.bits,decision.value)==(bits,value),"readback":report(decision)}
    print(json.dumps(status,ensure_ascii=False),file=sys.stderr)
    print(text)


def report(result):
    info = result_dict(result)
    if result.bits > 48:
        # Keep exact 64-bit values in clients using IEEE-754 JSON numbers.
        info["value"] = str(result.value)
    return info


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    choices = p.add_subparsers(dest="action",required=True)
    gen = choices.add_parser("keygen",help="Create one new 0600 key outside version control")
    gen.add_argument("path",type=Path)
    read = choices.add_parser("read",help="Inspect a file or standard input")
    audit = choices.add_parser("certify",help="Audit a P8d presence-only text for one word edit (S32)")
    grammar = choices.add_parser("grammar",help="Write a fictional sentence for a grammar exercise, up to 2 bytes")
    grammar.add_argument("--lang",choices=("ru","en"),default="ru")
    daylight = choices.add_parser("daylight",help="Illustrate seasons with four real places, up to 2 bytes")
    daylight.add_argument("--lang",choices=("ru","en","de"),default="ru")
    ex = choices.add_parser("example",help="Create an illustrative calculation")
    story = choices.add_parser("story",help="Illustrate a spreadsheet mistake using fictional orders")
    story.add_argument("--lang",choices=("ru","en"),default="ru")
    events = choices.add_parser("events",help="Write fictional events supporting a mark alone or 1 to 8 bytes")
    events.add_argument("--lang",choices=("ru","en"),default="ru")
    game = choices.add_parser("game",help="Create a picture game in English with up to 8 bytes")
    game.add_argument("--theme",choices=("concert","picnic"),default="concert")
    order = choices.add_parser("order",help="Arrange 10 to 24 unnumbered independent items")
    edit = choices.add_parser("edit",help="Select approved phrases in a prepared JSON document")
    chat = choices.add_parser("ask",help="Obtain a single response from a local model")
    for cmd in (read,audit,ex,story,events,daylight,grammar,game,order,edit,chat):
        key = cmd.add_mutually_exclusive_group(required=True)
        key.add_argument("--demo-key",type=int,help="Public study seed")
        key.add_argument("--key-file",type=Path)
        cmd.add_argument("--alpha",type=float,choices=(.001,.01),default=.001)
        cmd.add_argument("--tokenizer",type=Path,default=os.environ.get("WM_TOKENIZER"),
                         help="Pinned Qwen3-0.6B tokenizer.json, or set WM_TOKENIZER")
        if cmd in (read,audit,order,edit):
            cmd.add_argument("file",nargs="?",default="-")
        if cmd not in (read,audit):
            load = cmd.add_mutually_exclusive_group()
            load.add_argument("--message",help="Printable text in UTF-8")
            load.add_argument("--value",type=int,help="Omit for a watermark alone")
            cmd.add_argument("--bits",type=int,choices=tuple(range(8,65,8)) if cmd==events else (8,16,32,64))
    ex.add_argument("domain",choices=[d.name for d in DOMAINS])
    ex.add_argument("--lang",choices=("ru","en"),default="ru")
    chat.add_argument("prompt")
    chat.add_argument("--models",type=Path,required=True)
    chat.add_argument("--model",choices=("ar4","ar","fast"),default="ar4")
    chat.add_argument("--threads",type=int,default=2)
    chat.add_argument("--seed",type=int)
    return p


def main(argv=None):
    p = cli()
    args = p.parse_args(argv)
    try:
        if args.action == "keygen":
            with open(args.path,"xb",opener=lambda name,flags:os.open(name,flags,0o600)) as f:
                f.write(ExerciseKey.fresh().to_bytes())
            return
        if args.tokenizer is None and args.action=="ask":
            args.tokenizer = args.models/"Qwen3-0.6B/tokenizer.json"
        key = key_material(args)
        if args.tokenizer is None and (not isinstance(key,UniversalKey) or args.action not in ("events","read","game","story","daylight","grammar")):
            raise ValueError("Use --tokenizer or set WM_TOKENIZER to the Qwen3 vocabulary path")
        tok = vocabulary(args.tokenizer) if args.tokenizer is not None else None
        if args.action == "certify":
            from dataclasses import asdict
            from .local_race import LocalRace
            from .word_heads import HeadReader
            text = read_text(args.file)
            audit = HeadReader(LocalRace(tok,key.prose))
            t = time.perf_counter()
            cert = audit.certify(text)
            print(json.dumps(dict(profile="S32",scope="P8d presence only",alpha=args.alpha,
                                  detected=cert.clean<=args.alpha,certified=cert.worst<=args.alpha,
                                  worst=cert.worst,**asdict(cert),
                                  read_ms=round((time.perf_counter()-t)*1000,3))))
            return
        factory = (CompleteExerciseReader if isinstance(key,ExerciseKey) else
                   CautiousReader if isinstance(key,DaylightKey) else
                   UniversalReader if isinstance(key,UniversalKey) else
                   ThemedReader if isinstance(key,JointKey) else CombinedReader)
        reader = factory(tok,key,fast_scores=True)
        if args.action == "read":
            text = read_text(args.file)
            t = time.perf_counter()
            result = reader.detect(text,alpha=args.alpha)
            info = report(result)
            info["reader"] = ("R10c" if isinstance(key,ExerciseKey) else
                              "R9b" if isinstance(key,DaylightKey) else
                              "R8" if isinstance(key,UniversalKey) else
                              "R7c" if isinstance(key,JointKey) else "R5")
            info["read_ms"] = round((time.perf_counter()-t)*1000,3)
            print(json.dumps(info,ensure_ascii=False))
        else:
            generate(args,key,reader,tok)
    except (OSError,ValueError,RuntimeError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
