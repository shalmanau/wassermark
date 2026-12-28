"""Two author-side realizations of one classroom design. Not used by readers."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


REQUEST = ("How could a teacher test whether a new way of studying improves children's "
           "memory for paired facts? Give a concrete example of a fair experiment, a "
           "possible source of bias and a follow-up.")
SHAPE = 10, 11
SEED = 220751
PEER = (2, 3, 13, 14, 24, 25)


def plans():
    rng = np.random.default_rng(SEED)
    n, q = SHAPE
    return np.vstack([np.stack([rng.permutation(q) for _ in range(n)], axis=1)
                      for _ in range(3)])


A = (
    (
        'name the capital of each country on a map',
        'recall the chemical symbol for each element',
        'tell which tree a leaf came from',
        'translate new words from another language',
        'remember who wrote each novel',
        'sort instruments into families in an orchestra',
        'recognise the artist behind each painting',
        'identify animals by the tracks they leave',
        'explain what different road signs mean',
        'put names to the shapes in a geometry lesson',
        'recognise constellations in the night sky',
    ),
    (
        'studying with a pack of flashcards',
        'placing facts along an imaginary route through a house',
        'making up a rhyme for each pair',
        'watching a series of short cartoons',
        'practising a hand movement for every pair',
        'sketching a picture to go with each fact',
        'weaving the facts into a story',
        'singing the facts to a familiar melody',
        'taking practice tests with instant corrections',
        'playing back a recording of their own voices',
        'fitting pieces of a learning puzzle together',
    ),
    (
        'During a session at the public library',
        'At a summer camp where the children stay overnight',
        'In a workshop at the museum',
        'At a weekend class hosted by the town theatre',
        'In a small village school',
        'At an open day on a university campus',
        'At our local youth centre',
        'With a group of families who teach their children at home',
        'After classes at an inner-city school',
        'At a book fair for young readers',
        'During a science festival for children',
    ),
    (
        'the keenest pupils might all choose the new activity',
        'one group might know more of the material before the lesson',
        'the children with private tutors might all prefer the same option',
        'the most rested children might opt for the new activity',
        'fast readers might be drawn to one of the methods',
        'the older pupils might favour one approach',
        'some might choose the new approach because they had tried it before',
        'one group might receive more help from parents at home',
        'the children who get nervous about tests might favour one option',
        'pupils who can concentrate for longer might prefer one method',
        'children with a good memory might be drawn to the same activity',
    ),
    (
        'toss a coin',
        'roll a die and use odd or even',
        'have a computer make a random choice',
        'draw one of two differently coloured balls from a cloth bag without looking',
        'spin a pointer over two equal halves of a circle',
        'turn over a card from a shuffled deck and use red or black',
        'ask them to draw straws, one short and one long, with the ends hidden',
        'take a sealed envelope containing a randomly assigned name',
        'mix two identical boxes with one name inside each and open one',
        'put their two numbers on slips in a hat and draw one',
        'ask a neutral helper to shuffle two tokens face down and turn one over',
    ),
    (
        'give both children the same amount of study time',
        'have the same teacher conduct both lessons',
        'give everyone the same number of pairs to learn',
        'present the facts in the same order',
        'keep the lighting identical for everyone',
        'keep background noise at the same level',
        'describe the learning goal to everyone in exactly the same words',
        'give the children equally long breaks',
        'start both lessons at the same time of day',
        'offer everyone the same reward for taking part',
        'limit adult help equally in both groups',
    ),
    (
        'fill in the missing partner for each item on a worksheet',
        'draw lines between matching entries in two scrambled columns',
        'give the matching answers out loud without seeing any options',
        'pick the right match from four choices for each question',
        'find the deliberately misplaced partners on a sheet',
        'list as many complete pairs as they could remember without any clues',
        'arrange loose paper labels in pairs',
        'decide whether each suggested match was true or false',
        'choose partners from a bank of answers that included some extras',
        'put right the mistakes on a pretend pupil’s answer sheet',
        'complete a chart with gaps in both columns',
    ),
    (
        'The marker would not know which method each child used.',
        'Before starting, I would write down a precise rule for awarding marks.',
        'A second teacher would check the scores independently.',
        'I would keep the questions out of sight until the test.',
        'The children would sit far enough apart to prevent copying.',
        'All study aids would be put away before the test.',
        'The teacher would give no clues during the test.',
        'I would also note who left the trial before finishing.',
        'Everyone would have the same time to finish the test.',
        'I would first try the questions with other pupils to catch ambiguous wording.',
        'I would decide in advance when an incomplete answer earned partial credit.',
    ),
    (
        'compare the average scores',
        'compare the middle scores after sorting each group’s results',
        'compare the fractions of children with full marks',
        'plot a histogram of scores for each group',
        'put the two box plots side by side to compare spread and centre',
        'compare the proportions reaching a pass mark set in advance',
        'plot each child’s score as a dot in the appropriate group',
        'compare how often the groups missed each individual fact',
        'estimate how often a child using the new method would beat a randomly chosen reader',
        'check what fraction of each group failed to get a single answer right',
        'report a confidence interval for the difference between groups',
    ),
    (
        'test the children again several months later',
        'repeat the study in another country',
        'run a similar trial with adult learners',
        'try a different subject on the school curriculum',
        'run a larger trial with many more pupils',
        'ask an independent team to repeat the study',
        'see whether a shorter lesson gives a similar result',
        'check whether the same pattern holds for children with dyslexia',
        'try both approaches again without a teacher present',
        'repeat the lessons in another language',
        'repeat the trial once the new activity has lost its novelty',
    ),
)


B = (
    (
        'match capital cities to their countries',
        'match elements on the periodic table to their letter codes',
        'link leaf samples to the right trees',
        'remember what unfamiliar foreign words mean',
        'connect book titles to their authors',
        'learn which family each musical instrument belongs to',
        'name the painters of celebrated works of art',
        'say which animal made each set of footprints',
        'interpret the signs that drivers see beside a road',
        'identify the figures shown in a set of geometry diagrams',
        'connect groups of stars to the names of constellations',
    ),
    (
        'review the two sides of a set of study cards',
        'use a memory palace, picturing each pair in a different room',
        'turn the pairs into rhyming lines',
        'learn from brief animations',
        'act out each association with a gesture',
        'invent a little drawing for each pairing',
        'link the material in a short narrative',
        'set the material to music and sing it',
        'work through a quiz that explains each answer straight away',
        'record themselves saying the pairs and listen to the playback',
        'solve a jigsaw that joins each item to its partner',
    ),
    (
        'at a lesson in the local lending library',
        'at a residential camp during the summer holidays',
        'among youngsters attending a museum class',
        'on a Saturday at a theatre workshop',
        'at a school in the countryside',
        'during a university event for visiting families on open day',
        'among members of a neighbourhood club for young people',
        'among children who are home schooled by their families',
        'during an after-school session in the city',
        'at a lesson held during an exhibition of books',
        'at a children’s event during a festival of science',
    ),
    (
        'enthusiasm for the topic',
        'familiarity with the facts before teaching began',
        'access to extra lessons with a personal tutor',
        'how well the children slept the previous night',
        'how quickly each pupil can read',
        'differences in the ages of the pupils',
        'previous experience with the proposed learning activity',
        'educational support from parents',
        'fear of taking exams',
        'the ability to stay focused for long periods',
        'natural ability to memorise things',
    ),
    (
        'let heads or tails settle who does what',
        'assign one method to odd numbers on a die and the other to even numbers',
        'let software randomly allocate the two tasks',
        'use a blind draw from a bag containing a blue ball and a green one',
        'use a spinner with two equally sized sections',
        'deal a card at random, with red and black representing the two tasks',
        'have the partners pull concealed straws of different lengths',
        'open a sealed envelope with a random allocation inside',
        'mix two identical containers with the pupils’ names hidden inside and pick one',
        'pull one of their numbered tickets out of a hat',
        'let an impartial observer mix two counters face down and flip one',
    ),
    (
        'the length of the study session',
        'the instructor',
        'the total number of items studied',
        'the order of presentation',
        'the level of illumination in the room',
        'the amount of sound in the background',
        'the wording of the common instructions',
        'the duration of rest periods',
        'the starting time of the lesson',
        'the incentive for taking part',
        'the help available from grown-ups',
    ),
    (
        'supply a missing answer for every prompt in writing',
        'join related items from two jumbled lists with a pencil line',
        'respond orally to each prompt with no alternatives to choose from',
        'select one answer per question on a multiple choice test',
        'flag pairings that were intentionally wrong',
        'recall complete associations without being shown either half',
        'sort separate pieces of paper into matching sets of two',
        'mark proposed combinations as true or false',
        'find matches in a word bank containing distractors',
        'fix the mismatches made by an imaginary classmate',
        'fill in a two-column table where either side of a pair may be absent',
    ),
    (
        'I would hide group membership from the examiner.',
        'I would complete the marking guide before running the trial.',
        'Two people would mark the work independently.',
        'No pupil would get an early look at the assessment.',
        'I would space the pupils out so nobody could see a neighbour’s answers.',
        'I would collect all learning materials before anyone answered.',
        'No hints from the instructor would be allowed.',
        'I would keep track of any children who dropped out.',
        'The deadline for completing the test would apply equally to everyone.',
        'A pilot with other children would identify questions open to more than one interpretation.',
        'Rules for giving some points for a partly right answer would be agreed beforehand.',
    ),
    (
        'the gap between the means',
        'the difference between the two medians',
        'the share in each group answering everything correctly',
        'the shape of the two score distributions in separate histograms',
        'a pair of box-and-whisker diagrams of the scores',
        'the percentage in each group that cleared a predefined threshold',
        'a dot plot showing every pupil’s mark by group',
        'the relative frequency of mistakes on each item',
        'the probability of a higher mark for a random pupil on the new method than for a random pupil on the old one',
        'the percentage in each group who earned no points at all',
        'an interval estimate showing how uncertain the difference is',
    ),
    (
        'check how much the pupils still remember after a few months',
        'arrange another trial abroad',
        'do the same experiment with grown-ups',
        'switch to a different area of the curriculum',
        'increase the number of participants in a fresh experiment',
        'invite researchers with no connection to the study to replicate it',
        'reduce the teaching time in a second experiment',
        'repeat it with learners who have dyslexia',
        'compare the two methods when pupils work on their own without an instructor',
        'change the language of instruction in a replication',
        'wait until pupils are used to the activity and run the test again',
    ),
)


def realise(plan, style):
    if style not in ('A', 'B') or len(plan) != SHAPE[0] or not all(0 <= j < SHAPE[1] for j in plan):
        raise ValueError('invalid plan or style')
    source = A if style == 'A' else B
    topic, method, setting, bias, randomize, control, test, protect, display, repeat = (
        row[j] for row, j in zip(source, plan, strict=True))
    if style == 'A':
        return (
            f"{setting}, I would test whether {method} helps children {topic}. "
            f"Letting them choose how to study could mislead us because {bias}. "
            f"Instead, pair the pupils. For each pair, {randomize} to decide who tries "
            f"the new method. The other child reads the same facts in a booklet. "
            f"To keep the comparison fair, I would {control}. "
            f"I would arrange a test the next day and ask everyone to {test}. {protect} "
            f"I would then {display}, allowing for differences that might arise by chance. "
            f"Before recommending the method more widely, I would {repeat}."
        )
    return (
        f"Suppose we want children to {topic}. We could run a trial {setting}. "
        f"One pupil in each pair would {method}, while the partner would study the same "
        f"material by reading it. We would keep {control} the same for both. "
        f"If we let pupils pick their own group, the result might reflect {bias} "
        f"instead of the lesson. For each pair we could {randomize}. "
        f"{protect} Both groups would return for the same test a day later. "
        f"The task would be to {test}. I would look at {display} and consider how much "
        f"of the apparent difference chance could explain. As a follow-up, I would {repeat}."
    )


def peer_request(folder):
    roles = list(json.loads(Path(__file__).with_name('roles.json').read_text()).values())
    plan = plans()
    cases = [dict(id=i, details=[r[j] for r, j in zip(roles, plan[i], strict=True)]) for i in PEER]
    path = Path(folder)/'peer_input.json'
    if path.exists() and json.loads(path.read_text())['cases'] != cases:
        raise ValueError('independent input did not match')
    return cases
