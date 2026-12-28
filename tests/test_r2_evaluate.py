"""Audit the two experimental arm counts and conservative edited denominators."""
import pytest

from research.qwen7.blind import ORDER, groups, packet, ratings
from research.qwen7.evaluate import Decision, outcomes


def test_blinded_grades(tmp_path):
    questions = [dict(prompt='P',answer='A',support='S')]*6
    codes = {arm:str(j%3)+str((j//3)%3)+str(j//9) for j,arm in enumerate(ORDER)}
    records = {(*arm,i):dict(text=text) for arm,text in codes.items() for i in range(6)}
    packet(questions,records,tmp_path)
    assert len({key for row in groups() for key in row})==60
    path = tmp_path/'scores'
    rows = []
    for i in range(6):
        lines = (tmp_path/f'{i+1:02}.txt').read_text().splitlines()
        rows.append(' '.join(s.split()[-1] for s in lines[2:]))
    path.write_text('\n'.join(rows))
    assert ratings(path)=={k:row['text'] for k,row in records.items()}
    path.write_text('\n'.join(rows[:-1]))
    with pytest.raises(ValueError):
        ratings(path)


def test_preserve_number_and_reject_wrong_tag():
    x,y,z = Decision(.0001,True), Decision(.002,False), Decision(.6,True)
    result = outcomes([(x,x,'222'),(x,z,'111'),(z,x,'221'),(y,x,'222')],'auto',8)
    assert result['raw_exact']==3
    assert result['0.01']==dict(accepted=3, correct=2,wrong=1,refused=1,started=3,retained=1,strict_correct=1,
                                 facts_correct=1,language_correct=1,detailed_correct=1)
    assert result['0.001']==dict(accepted=2, correct=2,wrong=0,refused=2,started=3,retained=1,strict_correct=1,
                                 facts_correct=1,language_correct=1,detailed_correct=1)
    assert 'strict_correct' not in outcomes([(x,x,None)],'auto',8)['0.01']
