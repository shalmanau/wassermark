"""The editor displays exact packed input sizes but treats output capacity as uncertain."""
from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import subprocess

import pytest

from research.meaning_capacity.export import generate
from wassermark.meaning_text import width_for


MAIN=Path(__file__).parents[1]/'src/wassermark/studio/main.js'


def test_size_model_is_current():
    assert generate() in MAIN.read_text()


def execute(expr,values):
    node=shutil.which('node')
    if not node:pytest.skip('requires Node.js for the JS/Python equivalence test')
    script=MAIN.read_text()
    pure=script[script.index('const sizeModel = '):script.index('function controls()')]
    code='const byteCount = s => new TextEncoder().encode(s).length;\n'+pure+'''
const examples = JSON.parse(require("fs").readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(examples.map('''+expr+''')));'''
    return json.loads(subprocess.run([node,'-e',code],check=True,text=True,capture_output=True,
                          input=json.dumps(values,ensure_ascii=False)).stdout)


def test_packed_bits_match_reader():
    rnd=random.Random(119)
    values=['1','h','Я','hu','да','6wYqT2Zp','Привет','036cf7c6aea61b1f','1'*16,
            '0Aa1'*4,'1'*96,'Ю'*48,'🧭'*24,'漢'*32,'ё','яя','aя','€']
    for alphabet in ('0123456789','A4Zabc ','хлебёж','Солёное ','abcdef12345','Д!a|—»\n123🧭'):
        for i in range(1,97):
            s=''.join(rnd.choices(alphabet,k=i))
            if s.strip() and len(s.encode())<=96:values.append(s)
    assert execute("s => requiredBits(s, false)",values)==[width_for(x) for x in values]
    assert execute("s => requiredBits(s, true)",['h','а','9'])==[14]*3


def test_only_warn_in_fitted_range():
    docs=['Текст ' * n for n in (119,120,832,833)]+['Hello '*140]
    assert execute("s => capacityWarning(s, s.trim().split(' ').length, 83)",docs)==[False,True,True,False,False]


def test_proposal_ceiling_combines_offsets_and_resolved_words():
    node=shutil.which('node')
    if not node:pytest.skip('requires Node.js')
    script=MAIN.read_text()
    pure=script[script.index('function proposalBudget'):script.index('function offerEdits')]
    payloads=[
        ([dict(old='cat',new='dog')],'the cat and the cat'),
        ([dict(old='cat',new='dog',occurrence=2)],'the cat and the cat'),
        ([dict(old='cat',new='dog')],'wildcat cat-like'),
        ([dict(old='кот',new='заяц'),dict(old='кот',new='заяц'),
          dict(old='кот спит',new='заяц отдыхает'),dict(old='спит',new='отдыхает')],'кот спит'),
        ([dict(start=2,end=5,text='dog',kind='model'),dict(old='cat',new='dog')],'🦉 cat'),
        ([dict(old='z',new='c',occurrence=i+1) for i in range(512)],'z '*512)]
    code=pure+'''const args=JSON.parse(require('node:fs').readFileSync(0,'utf-8'));
    console.log(JSON.stringify(args.map(([rows,doc])=>proposalBudget(rows,doc))));'''
    actual=json.loads(subprocess.run([node,'-e',code],check=True,text=True,capture_output=True,
                          input=json.dumps(payloads)).stdout)
    assert [(a['matches'],a['bits']) for a in actual]==[(0,0),(1,1),(0,0),(3,2),(1,1),(512,512)]


def test_review_only_removes_unapproved_edits():
    node=shutil.which('node')
    if not node:pytest.skip('requires Node.js')
    script=MAIN.read_text()
    pure=script[script.index('function reviewSelection'):script.index('function offerEdits')]
    rows=[dict(old='cat',new='pet',cost=1.5),dict(old='saw',new='viewed'),dict(old='ran',new='raced')]
    cases=[dict(review='current',keep=[3,1]),dict(review='current',keep=[]),
           dict(review='stale',keep=[1]),dict(review='current',keep=[1,1]),
           dict(review='current',keep=[0]),dict(review='current',keep=[4]),
           dict(review='current',keep=['1']),dict(review='current',keep=[True]),
           dict(review='current',keep=[1],new='another'),None]
    code=pure+'''const [rows,cases]=JSON.parse(require('node:fs').readFileSync(0,'utf-8'));
    console.log(JSON.stringify(cases.map(a=>reviewSelection(a,"current",JSON.stringify(rows)))));'''
    output=subprocess.run([node,'-e',code],check=True,text=True,capture_output=True,
                          input=json.dumps([rows,cases]))
    assert json.loads(output.stdout)==[[rows[0],rows[2]],[]]+[None]*8


def test_four_byte_capacities_match_local_writer():
    from wassermark.meaning_literal import local_required as required
    values=['deadbeef','DeAd5eF0','00123105','FFFFFFFF','сэ','g0!*','HiЯ','Д','abcdefghi']
    assert execute("s => {return localBits(s, false, false);}",values)==[required(x) for x in values]


def test_short_alphabets_match_local_writer_for_different_document_lengths():
    from wassermark.meaning_literal import minimum_required

    cases = ['Test', 'xchg', 'BLUE', '4461', '999', 'знак', 'Лес', 'ЖИЗН', 'яо', 'КЛ',
             'dQ4!', 'fF0', 'F3#', 'сОл', '0x1А', '00f020a1', '8', '🙂', 'Я', 'ffф', 'ЯK0']
    for n in (100, 311, 312, 400, 408, 492, 1000):
        assert execute(f"s => localBits(s, false, false, {n})", cases) == [
            minimum_required(m, n) for m in cases
        ]
