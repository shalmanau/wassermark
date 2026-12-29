"""S24 external set. All questions and notes written for this study."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).parent
SYSTEM = (
    "Answer this everyday question in clear, natural English that a curious teenager could follow. "
    "Give the direct answer first, explain why it works, and connect the explanation to the situation. "
    "Use the supplied facts accurately. Only add simple inferences from them. "
    "Write about 180 to 220 words in two or three short paragraphs with ten to fourteen complete sentences. "
    "Use your own wording. Do not mention the notes, repeat a point, give a title or make a list. "
    "End the answer with a complete sentence."
)
SCIENCE = (
    (
        "https://spaceplace.nasa.gov/moon-phases/en/",
        "The Moon looked like a thin crescent last week, and now I see about half a circle. "
        "What changed, and why is a half-lit disk sometimes called a quarter moon?",
        "For ordinary phases, the Sun lights about half the spherical Moon at a time. "
        "We see sunlight reflected by the part facing us. The Moon orbits Earth. "
        "Our view of that illuminated half changes with the Sun, Earth and Moon geometry. "
        "A waxing crescent follows new moon. At first quarter we see about half of the apparent disk lit. "
        "The name refers to progress through the phase cycle. Earth's shadow is relevant to a lunar eclipse, "
        "not to this weekly change.",
        "Phase geometry and reflected sunlight. Half the visible disk at first quarter, "
        "a quarter of the cycle since new moon. No ordinary Earth-shadow explanation."
    ),
    (
        "https://spaceplace.nasa.gov/seasons/en/",
        "I am packing for a video project with a friend in Australia. Why could a sunny June day for me "
        "in northern Europe be a winter day for my friend if we are on the same planet?",
        "Earth's spin axis is tilted relative to the perpendicular to its orbit. "
        "Its direction changes little during the year. In June the Northern Hemisphere tilts toward the Sun. "
        "More direct sunlight and longer days generally deliver more energy there. "
        "The Southern Hemisphere then has lower solar angles and shorter days. The roles reverse around December. "
        "Earth's varying distance from the Sun is shared by both hemispheres. A particular day's weather can vary.",
        "Axial tilt changes sunlight and day length in opposite directions. Seasons are not a simple "
        "distance effect or a prediction of the weather on a specific date."
    ),
    (
        "https://www.usgs.gov/special-topics/water-science-school/science/condensation-and-water-cycle",
        "My cold drink leaves a ring on my desk even when the lid is tight. "
        "Where does the water on the outside come from, and would an empty chilled glass do the same?",
        "Air around the glass can contain invisible water vapor. The cold surface cools nearby air. "
        "If the air next to the glass reaches its dew point, water can condense on the surface. "
        "Liquid drops can join, run down the sides and leave a ring. The wall need not leak. "
        "An empty glass cold enough can also collect drops. A dry room or a warmer surface may give little "
        "or no visible condensation. A coaster protects the desk without stopping condensation.",
        "Vapor from air condenses on a sufficiently cold surface. An empty cold glass can work too, "
        "with appropriate humidity. A tight lid does not by itself prevent this."
    ),
    (
        "https://www.usgs.gov/special-topics/water-science-school/science/evaporation-and-water-cycle",
        "I left two damp cotton cloths indoors, one spread out and one folded. "
        "How can they dry without boiling, and why does spreading one out often help?",
        "Liquid water can become water vapor at ordinary room temperature. Molecules have different energies. "
        "Some escape from the exposed surface. Evaporation needs energy from the cloth and its surroundings. "
        "Spread fabric exposes more damp surface to the air. Folds can trap moist air. "
        "Moving, relatively dry air helps carry released vapor away. Compare similar cloths with the same "
        "initial amount of water and surroundings. Drying time depends on conditions.",
        "Evaporation below boiling, molecules leaving a surface, larger exposed area and removal of vapor. "
        "No fixed time or unconditional guarantee."
    ),
    (
        "https://www.weather.gov/fgz/CloudsContrails",
        "Some white trails behind planes fade almost at once, and others grow wider and last for ages. "
        "What makes these trails, and why do they behave so differently?",
        "A jet can leave a condensation trail high in the sky. Exhaust provides warm moist air. "
        "It mixes with very cold surrounding air. In suitable conditions tiny ice crystals form and scatter light. "
        "In drier air the ice can turn back into vapor quickly. In air sufficiently humid with respect to ice "
        "the crystals can persist or grow. Winds at that altitude can spread a trail. "
        "Ground-level humidity alone does not determine the conditions at flight altitude.",
        "Cold-air mixing and ice, moisture at flight altitude governs persistence, winds can spread a trail. "
        "Avoid attributing every difference to the airplane."
    ),
    (
        "https://www.weather.gov/safety/lightning-science-thunder",
        "In a recording of a distant storm I see a flash, then hear a crack and a long rumble. "
        "How can one flash produce a sound that lasts so long, and why does the image arrive first?",
        "A lightning discharge heats air along a long channel very rapidly. "
        "This air expands abruptly and produces pressure waves that we hear as thunder. "
        "Light travels through air much faster than sound. Sound from the closest part of a channel "
        "reaches the microphone first. Other parts can be farther away and their sound arrives later. "
        "Different arrival times can extend the rumble. This recording is already made. "
        "No advice about going out in a storm is needed.",
        "Rapid heating and expansion cause thunder. Light arrives first. Contributions along the channel "
        "arrive at different times. Avoid assuming that a prolonged rumble requires many flashes."
    ),
)
EVERYDAY = (
    (
        "Our reading club has 45 minutes for a meeting. How can we give all six students an equal turn, "
        "allow some discussion after each turn and still leave a little time to pack up?",
        "The opening takes 3 minutes. Each of the six students wants to speak for 4 minutes. "
        "Give exactly 2 minutes of discussion after each student's talk. The room must be empty by minute 45. "
        "Packing takes 4 minutes. The discussion for the last speaker is just as important as for the first. "
        "Explain how to handle a long question without cutting anyone's speaking time.",
        "3 + 6 times (4 + 2) + 4 = 43, leaving 2 minutes spare. Equal treatment includes the last discussion. "
        "A feasible overrun policy must respect the room limit and all fixed times."
    ),
    (
        "We are choosing between two routes to a museum for a class trip. "
        "Which route should we plan for if arriving on time matters more than leaving late?",
        "We must reach the museum entrance by 10:00. From either bus stop we need 12 minutes to walk there. "
        "Route A leaves the school at 09:00 and is scheduled to arrive at the stop at 09:32. "
        "Route B leaves at 09:15 and is scheduled to arrive at the stop at 09:43. "
        "We want to allow for a possible 10-minute bus delay. Walking time stays fixed. "
        "No other travel stages or costs differ. Show both normal and delayed cases.",
        "Route A. Normal arrivals 09:44 and 09:55. Delayed arrivals 09:54 and 10:05. "
        "Only A covers a ten-minute delay. A larger delay is not guaranteed."
    ),
    (
        "Our class surveyed two groups about library hours. One student averaged the two percentages and got "
        "half in favor. Is that the right way to describe all the people we actually asked?",
        "In the first group 8 of 10 people favored longer opening hours. In the second group 6 of 30 agreed. "
        "Each person responded once. The two groups do not overlap. "
        "We want the fraction of these respondents who agreed, with each person counting equally. "
        "Explain what a simple average of the two percentages would describe and why surveying these groups "
        "alone need not tell us what the whole town wants.",
        "14 of 40 is 35 percent. The group percentages 80 and 20 average to 50 if groups have equal weight. "
        "Unequal group sizes and possible sampling bias must be distinguished."
    ),
    (
        "Two editing teams will revise one school magazine article while working offline. "
        "How should we combine their work without quietly losing a change?",
        "Both teams start with the same approved draft. One team checks the facts and one improves readability. "
        "Both may want to change the same sentence. They cannot see each other's edits until Friday. "
        "The team leader must deliver one final version. A separate copy of the original and a record of "
        "proposed edits are allowed. The final version must keep verified facts even if the wording changes. "
        "Suggest a practical handover and one check for overlapping changes.",
        "Preserve the common base and independent revisions. Compare each to that base, handle overlap explicitly, "
        "protect factual corrections, check the merged version and designate one final copy."
    ),
    (
        "We want to find out whether a new sign helps visitors locate the school library. "
        "How could we run a fair small trial before printing permanent signs?",
        "Use two temporary sign designs, the old one and the proposed one, in the same position. "
        "You have two groups of first-time visitors and can randomly assign each visitor to one design. "
        "Do not give a visitor a second try. People might learn the route or follow someone else. "
        "Keep the starting point and instructions the same. Decide in advance what counts as success. "
        "We care about finding the entrance without help. No names need to be recorded.",
        "Random allocation, comparable conditions, first visits only and no following. "
        "Predefined unaided success measured for each group. A small trial can be inconclusive."
    ),
    (
        "A podcast club records several interviews on the same day. We have the audio and a folder of "
        "anonymous transcripts. How can we check each transcript belongs to the right recording before editing?",
        "Recordings may have similar lengths. Several interviews cover the same topic. "
        "Each recording has an internal file number, but the transcript filenames may have been mixed up. "
        "A transcript may miss a sentence. We can listen to short passages and compare the distinctive wording, "
        "including the order of exchanges. The club can keep a private matching table. "
        "Handle unresolved cases without guessing or collecting the speakers' names.",
        "Compare distinctive passages in order at more than one place. Duration or topic alone is weak. "
        "Record verified links using file numbers and explicitly hold unresolved cases."
    ),
)


def questions():
    rows = []
    for url,prompt,notes,check in SCIENCE:
        rows.append(dict(group="science",url=url,question=prompt,notes=notes,check=check))
    for prompt,notes,check in EVERYDAY:
        rows.append(dict(group="everyday",url=None,question=prompt,notes=notes,check=check))
    return rows


def task(i,item):
    return dict(prompt=item["question"]+"\n\nFacts to work from\n"+item["notes"],system=SYSTEM,
                source=f"s24/{i+1:02d}",arm="plain",channel="plain",bits=0,payload=None,
                key=0,seed=624111+i)


def pack():
    data = [task(i,item) for i,item in enumerate(questions())]
    raw = "".join(json.dumps(a,ensure_ascii=False)+"\n" for a in data).encode()
    digest = hashlib.sha256(raw).hexdigest()
    config = json.loads((HERE.parent/"paired_entities/gpu.json").read_bytes())
    config.update(entry="research/auto_rewrite/gpu.py",
                  args=["/kaggle/temp/wassermark/questions.jsonl",
                        "/kaggle/temp/models","/kaggle/working/auto-drafts",digest])
    (HERE/"gpu_input.jsonl").write_bytes(raw)
    (HERE/"gpu.json").write_text(json.dumps(config,indent=2)+"\n")
    print(len(data),digest)


if __name__=="__main__":
    pack()
